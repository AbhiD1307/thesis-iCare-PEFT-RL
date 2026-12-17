"""Private Mini Carebot chat and matched, single-turn adapter comparisons."""
from __future__ import annotations

import argparse
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch

from icare_ft.config import add_common_args, load_config
from icare_ft.demo.presentation import render_page
from icare_ft.device import load_model_and_tokenizer
from icare_ft.prompts import split_reasoning, system_prompt

TRAITS = ("", "agreeable", "extraversion", "openness", "conscientiousness", "neuroticism")
MAX_BYTES = 256 * 1024
MAX_TURNS = 20


class InputError(ValueError):
    """A validation error safe to display to the presenter."""


def validate_request(data: dict, compare: bool) -> tuple[list, str, str]:
    if not isinstance(data, dict):
        raise InputError("Expected a JSON object.")
    message = data.get("message")
    if not isinstance(message, str) or not message.strip() or len(message) > 4000:
        raise InputError("Enter a fictional message of 1–4,000 characters.")
    trait = data.get("personality", "")
    if trait not in TRAITS:
        raise InputError("Choose a listed personality setting.")
    history = data.get("history", [])
    if not isinstance(history, list) or len(history) % 2 or len(history) > MAX_TURNS * 2:
        raise InputError("Invalid chat history. Start a new chat.")
    if compare and history:
        raise InputError("Comparisons use one prompt with no earlier turns.")
    for i, turn in enumerate(history):
        if (not isinstance(turn, dict) or turn.get("role") != ("user", "assistant")[i % 2]
                or not isinstance(turn.get("content"), str) or not turn["content"].strip()
                or len(turn["content"]) > 8000):
            raise InputError("Invalid chat turn. Start a new chat.")
    return ([{"role": t["role"], "content": t["content"]} for t in history], message.strip(), trait)


class Bot:
    def __init__(self, cfg: dict, adapter: str | None, max_new_tokens: int, max_history_tokens: int):
        self.model, self.tok = load_model_and_tokenizer(cfg["model"], adapter=adapter)
        self.model.eval()
        self.has_adapter = bool(adapter)
        self.gen = cfg["generation"]
        self.bot = cfg["prompting"]["bot"]
        self.seed = cfg["seed"]
        self.max_new_tokens = max_new_tokens
        self.max_history_tokens = max_history_tokens
        self.lock = threading.Lock()  # Adapter state and sampling are shared by all browser tabs.

    def _prompt_ids(self, history: list[dict], message: str, personality: str):
        scores = {personality: 1.0} if personality else None
        sys = {"role": "system", "content": system_prompt(self.bot, personality=scores)}
        turns = history
        while True:
            msgs = [sys] + turns + [{"role": "user", "content": message}]
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if ids.shape[-1] <= self.max_history_tokens:
                return ids.to(self.model.device)
            if not turns:
                raise InputError("This message exceeds the model’s input budget. Shorten it and try again.")
            turns = turns[2:]  # Drop complete exchanges. Never silently crop the current message.

    def _generate(self, ids) -> dict:
        start = time.perf_counter()
        out = self.model.generate(
            ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
            do_sample=True, temperature=self.gen["temperature"], top_p=self.gen["top_p"],
            pad_token_id=self.tok.pad_token_id,
        )
        new = out[0, ids.shape[-1]:].tolist()
        seconds = time.perf_counter() - start
        raw = self.tok.decode(new, skip_special_tokens=True)
        _, reply = split_reasoning(raw)
        if not reply:
            raise RuntimeError("Empty model response")
        return {"reply": reply, "seconds": round(seconds, 2), "new_tokens": len(new),
                "truncated": len(new) == self.max_new_tokens and new[-1] != self.tok.eos_token_id}

    @torch.no_grad()
    def reply(self, history: list[dict], message: str, personality: str) -> dict:
        with self.lock:
            return self._generate(self._prompt_ids(history, message, personality))

    @torch.no_grad()
    def compare(self, message: str, personality: str) -> dict:
        if not self.has_adapter:
            raise InputError("Restart with --adapter to compare two models.")
        with self.lock:
            ids = self._prompt_ids([], message, personality)
            # One model allocation. PEFT restores the adapter even if generation raises.
            with self.model.disable_adapter():
                torch.manual_seed(self.seed)
                baseline = self._generate(ids)
            torch.manual_seed(self.seed)
            adapted = self._generate(ids)
            return {"baseline": baseline, "adapted": adapted}


def make_handler(bot: Bot, token: str, page: bytes):
    class Handler(BaseHTTPRequestHandler):
        def _authorized(self) -> bool:
            supplied = parse_qs(urlparse(self.path).query).get("token", [""])[0]
            return secrets.compare_digest(supplied.encode(), token.encode())

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict):
            self._send(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self):
            if urlparse(self.path).path != "/" or not self._authorized():
                return self._send(403, b"Open the private URL printed in the terminal.", "text/plain")
            self._send(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/chat", "/compare") or not self._authorized():
                return self._json(403, {"error": "Open the current private link from the terminal."})
            if self.headers.get_content_type() != "application/json":
                return self._json(415, {"error": "Expected JSON."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BYTES:
                    return self._json(413, {"error": "Request too large or empty. Start a new chat."})
                data = json.loads(self.rfile.read(length))
            except (ValueError, RecursionError):
                return self._json(400, {"error": "Invalid JSON request."})
            try:
                history, message, trait = validate_request(data, path == "/compare")
                result = (bot.compare(message, trait) if path == "/compare"
                          else bot.reply(history, message, trait))
            except InputError as exc:
                return self._json(400, {"error": str(exc)})
            except Exception:
                # Never expose paths, model exceptions, or the prompt in browser errors or logs.
                return self._json(500, {"error": "Generation failed. Try a shorter example or restart the demo."})
            self._json(200, result)

        def log_message(self, *args):
            pass  # No request or conversation logs.

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--adapter", help="Local LoRA adapter. Enables matched comparisons and adapter chat.")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--max-history-tokens", type=int, default=1024)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if not 0 <= args.port <= 65535 or min(args.max_new_tokens, args.max_history_tokens) < 1:
        ap.error("Use a valid port and positive token limits.")
    if args.adapter and not (Path(args.adapter) / "adapter_config.json").is_file():
        ap.error("Missing adapter_config.json. Check --adapter or omit it for baseline chat.")

    print("Loading model …", flush=True)
    bot = Bot(cfg, args.adapter, args.max_new_tokens, args.max_history_tokens)
    token = secrets.token_urlsafe(24)
    page = render_page(cfg, args.adapter)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(bot, token, page)) as server:
        port = server.server_port
        print(f"Mini Carebot ready. Private link (do not share):\n"
              f"http://127.0.0.1:{port}/?token={token}\n"
              "Use fictional examples only. Stop with Ctrl+C.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
