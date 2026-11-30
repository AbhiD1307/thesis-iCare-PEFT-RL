"""Mini Carebot: a local web chat with Llama-2 + Carebot's production prompt (research demo).

Runs a small web server on the GPU machine (standard library only) bound to 127.0.0.1, protected by a
random token in the URL. Open it from your laptop through an SSH tunnel:

  DAIS3:   bash scripts/run_chat.sh                  # prints the URL with the token
  Laptop:  ssh -N -L 7860:localhost:7860 adeshm2@dais3.uwb.edu
           open the printed http://localhost:7860/?token=... in a browser

Compare models:  bash scripts/run_chat.sh --adapter outputs/sft_qlora_r16/adapter
Nothing typed into the chat is written to disk.
"""
from __future__ import annotations

import argparse
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import torch

from icare_ft.config import add_common_args, load_config
from icare_ft.device import load_model_and_tokenizer
from icare_ft.prompts import system_prompt

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Mini Carebot (research demo)</title>
<style>
body{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:760px;margin:24px auto;padding:0 12px;color:#1d2633}
h1{font-size:22px;margin:0 0 4px} .sub{color:#5a6576;font-size:13px;margin-bottom:10px}
.warn{background:#fcf1f2;border-left:4px solid #9b2c3a;padding:8px 10px;font-size:13px;margin-bottom:12px}
#log{border:1px solid #d5dbe5;border-radius:8px;height:430px;overflow-y:auto;padding:12px;background:#fafbfd}
.m{margin:8px 0;padding:9px 12px;border-radius:10px;max-width:85%;white-space:pre-wrap;line-height:1.4}
.u{background:#3d5a8a;color:#fff;margin-left:auto} .b{background:#e8edf5}
.row{display:flex;gap:8px;margin-top:10px} textarea{flex:1;height:58px;padding:8px;font:inherit;border-radius:6px;border:1px solid #c5cdd9}
button,select{font:inherit;padding:8px 12px;border-radius:6px;border:1px solid #3d5a8a;background:#3d5a8a;color:#fff;cursor:pointer}
select{background:#fff;color:#1d2633} button.sec{background:#fff;color:#3d5a8a} .meta{font-size:12px;color:#5a6576;margin-top:6px}
</style></head><body>
<h1>Mini Carebot</h1><div class="sub">MODEL_INFO</div>
<div class="warn"><b>Research demo only.</b> Not for real crises. If you or someone else is in danger, call or text
<b>988</b> (US) or local emergency services. Nothing you type here is saved.</div>
<div class="row" style="margin:0 0 10px"><label style="align-self:center">User personality:</label>
<select id="pers"><option value="">neutral (no scores)</option><option>agreeable</option><option>extraversion</option>
<option>openness</option><option>conscientiousness</option><option selected>neuroticism</option></select>
<button class="sec" onclick="reset()">New chat</button></div>
<div id="log"></div>
<div class="row"><textarea id="msg" placeholder="Type a message and press Enter..."></textarea><button id="send" onclick="send()">Send</button></div>
<div class="meta" id="meta"></div>
<script>
const token=new URLSearchParams(location.search).get('token'); let history=[];
const log=document.getElementById('log'), msg=document.getElementById('msg'), meta=document.getElementById('meta');
function add(text,cls){const d=document.createElement('div');d.className='m '+cls;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
function reset(){history=[];log.innerHTML='';meta.textContent=''}
msg.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
async function send(){const t=msg.value.trim(); if(!t)return; msg.value=''; add(t,'u');
 const wait=add('...','b'); document.getElementById('send').disabled=true;
 try{const r=await fetch('/chat?token='+encodeURIComponent(token),{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({history:history,message:t,personality:document.getElementById('pers').value})});
   const j=await r.json(); if(!r.ok) throw new Error(j.error||r.status);
   wait.textContent=j.reply; history.push({role:'user',content:t},{role:'assistant',content:j.reply});
   meta.textContent=j.seconds.toFixed(1)+' s · '+j.new_tokens+' tokens';
 }catch(e){wait.textContent='[error] '+e.message}
 document.getElementById('send').disabled=false; msg.focus()}
</script></body></html>"""


class Bot:
    def __init__(self, cfg: dict, adapter: str | None, max_new_tokens: int, max_history_tokens: int):
        self.model, self.tok = load_model_and_tokenizer(cfg["model"], adapter=adapter)
        self.model.eval()
        self.gen = cfg["generation"]
        self.bot = cfg["prompting"]["bot"]
        self.max_new_tokens = max_new_tokens
        self.max_history_tokens = max_history_tokens
        self.lock = threading.Lock()  # one GPU, one generation at a time

    def _prompt_ids(self, history: list[dict], message: str, personality: str):
        scores = {personality: 1.0} if personality else None
        sys = {"role": "system", "content": system_prompt(self.bot, personality=scores)}
        turns = [t for t in history if t.get("role") in ("user", "assistant")]
        # Keep the most recent turns that fit (Carebot also trims history to a token budget).
        while True:
            msgs = [sys] + turns + [{"role": "user", "content": message}]
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if ids.shape[-1] <= self.max_history_tokens or not turns:
                return ids
            turns = turns[2:]

    @torch.no_grad()
    def reply(self, history: list[dict], message: str, personality: str) -> dict:
        import time
        with self.lock:
            ids = self._prompt_ids(history, message, personality).to(self.model.device)
            start = time.time()
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                      do_sample=True, temperature=self.gen["temperature"], top_p=self.gen["top_p"],
                                      pad_token_id=self.tok.pad_token_id)
            new = out[0, ids.shape[-1]:]
            return {"reply": self.tok.decode(new, skip_special_tokens=True).strip(),
                    "seconds": time.time() - start, "new_tokens": int(new.shape[0])}


def make_handler(bot: Bot, token: str, model_info: str):
    page = PAGE.replace("MODEL_INFO", model_info).encode()

    class Handler(BaseHTTPRequestHandler):
        def _ok_token(self) -> bool:
            return secrets.compare_digest(parse_qs(urlparse(self.path).query).get("token", [""])[0], token)

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if urlparse(self.path).path != "/" or not self._ok_token():
                return self._send(403, b"Forbidden: open the URL printed in the terminal (with ?token=...)", "text/plain")
            self._send(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            if urlparse(self.path).path != "/chat" or not self._ok_token():
                return self._send(403, json.dumps({"error": "forbidden"}).encode(), "application/json")
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                result = bot.reply(data.get("history", []), str(data.get("message", ""))[:4000],
                                   str(data.get("personality", "")))
                self._send(200, json.dumps(result).encode(), "application/json")
            except Exception as e:  # show the error in the page instead of dropping the connection
                self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")

        def log_message(self, *args):  # do not log requests (no chat content or tokens in logs)
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir to chat with a fine-tuned model")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--max-history-tokens", type=int, default=1024)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    print("loading model ...", flush=True)
    bot = Bot(cfg, args.adapter, args.max_new_tokens, args.max_history_tokens)
    token = secrets.token_urlsafe(16)
    info = f"{cfg['model']['name_or_path'].rstrip('/').split('/')[-1]}" + (f" + adapter {args.adapter}" if args.adapter else " (baseline)") \
        + f" · prompt: {cfg['prompting']['bot']}"
    server = HTTPServer(("127.0.0.1", args.port), make_handler(bot, token, info))
    print(f"\nMini Carebot ready ({info}).\n"
          f"1) On your laptop run:   ssh -N -L {args.port}:localhost:{args.port} adeshm2@dais3.uwb.edu\n"
          f"2) Then open:            http://localhost:{args.port}/?token={token}\n"
          f"Stop with Ctrl + C.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
