"""Mini Carebot checks that require neither network access nor model downloads."""
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from icare_ft.config import load_config
from icare_ft.demo import web_chat
from icare_ft.demo.presentation import EXAMPLES, RESULTS, render_page

ROOT = Path(__file__).parents[1]
CFG = load_config(ROOT / "configs/base.yaml")


class Model:
    device = "cpu"
    enabled = True

    def __init__(self):
        self.calls = []

    def eval(self):
        pass

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def generate(self, ids, **kwargs):
        self.calls.append((self.enabled, ids.clone(), torch.rand(1).item()))
        return torch.cat((ids, torch.tensor([[int(self.enabled) + 1, 0]])), dim=1)


class Tokenizer:
    pad_token_id = eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return ' '.join(item["content"] for item in messages)

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.ones(1, len(text), dtype=torch.long)}

    def decode(self, tokens, **kwargs):
        return "<reasoning>hidden</reasoning><response>" + ("on" if tokens[0] == 2 else "off") + "</response>"


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(web_chat, "load_model_and_tokenizer", lambda *a, **kw: (Model(), Tokenizer()))
    return web_chat.Bot(CFG, "test-adapter", 2, 1024)


def test_comparison_matches_prompt_and_random_draw_and_restores_adapter(bot):
    result = bot.compare("A fictional example", "openness")
    assert [result[key]["reply"] for key in ("baseline", "adapted")] == ["off", "on"]
    assert not result["baseline"]["truncated"]
    assert result["adapted"]["new_tokens"] == 2
    first, second = bot.model.calls
    assert not first[0] and second[0]
    assert torch.equal(first[1], second[1]) and first[2] == second[2]
    assert "openness personality" in bot.tok.messages[0]["content"]
    assert bot.reply([], "Next turn", "")["reply"] == "on"


def test_adapter_restored_even_if_base_generation_fails(bot, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("private details")
    monkeypatch.setattr(bot.model, "generate", fail)
    with pytest.raises(RuntimeError):
        bot.compare("Test", "")
    assert bot.model.enabled


def test_history_trim_preserves_complete_exchanges_and_current_input(bot):
    turns = [{"role": role, "content": text} for role, text in [
        ("user", "x" * 900), ("assistant", "old"), ("user", "recent"), ("assistant", "reply")]]
    bot.reply(turns, "current", "")
    assert bot.tok.messages[1:] == turns[-2:] + [{"role": "user", "content": "current"}]
    with pytest.raises(web_chat.InputError):
        bot.reply([], "a" * 1024, "")


class Request:
    def __init__(self, raw):
        self.raw = BytesIO(raw)
        self.sent = BytesIO()

    def makefile(self, *args):
        return self.raw

    def sendall(self, data):
        self.sent.write(data)


def call(bot, path="/compare", data=None, method="POST", token="demo", content="application/json"):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    request = Request((f"{method} {path}?token={token} HTTP/1.0\r\nContent-Type: {content}\r\n"
                       f"Content-Length: {len(body)}\r\n\r\n").encode() + body)
    handler = web_chat.make_handler(bot, "demo", b"<html>Demo</html>")
    handler(request, ("127.0.0.1", 0), SimpleNamespace())
    headers, body = request.sent.getvalue().split(b"\r\n\r\n", 1)
    return int(headers.split()[1]), headers, body


def test_private_access_and_cache_headers(bot, capsys):
    assert call(bot, "/", method="GET", token="wrong")[0] == 403
    assert call(bot, token="%C3%A9")[0] == 403
    status, headers, body = call(bot, "/", method="GET")
    assert status == 200 and body == b"<html>Demo</html>"
    assert b"Cache-Control: no-store" in headers and b"Referrer-Policy: no-referrer" in headers
    assert call(bot, data={"message": "Test prompt", "personality": ""})[0] == 200
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("body", [
    b"{", None, [], {}, {"message": " "}, {"message": "x" * 4001}, {"message": 1},
    {"message": "test", "personality": "an injected instruction"},
    {"message": "test", "history": [{"role": "user", "content": "unpaired"}]},
    {"message": "test", "history": [{"role": "system", "content": "x"}] * 2},
])
def test_rejects_invalid_inputs_before_generation(bot, body):
    assert call(bot, "/chat", body)[0] == 400
    assert not bot.model.calls


def test_compare_rejects_history_and_missing_adapter(bot):
    history = [{"role": "user", "content": "test"}, {"role": "assistant", "content": "reply"}]
    data = {"message": "next", "history": history}
    assert call(bot, data=data)[0] == 400
    assert call(bot, "/chat", data)[0] == 200
    bot.has_adapter = False
    assert call(bot, data={"message": "test"})[0] == 400


def test_body_limits_and_internal_errors(bot, monkeypatch):
    assert call(bot, data=b"x" * (web_chat.MAX_BYTES + 1))[0] == 413
    assert call(bot, data=b"{}", content="text/plain")[0] == 415
    def fail(*args):
        raise RuntimeError("private-path")
    monkeypatch.setattr(bot, "compare", fail)
    status, _, body = call(bot, data={"message": "private-prompt"})
    assert status == 500 and b"private" not in body


def test_rendered_demo_escapes_model_text_and_omits_local_paths():
    pairs = [{"baseline": {"reply": "</script><script>unsafe()"}, "adapted": {}} for _ in EXAMPLES]
    page = render_page(CFG, "/private/location/smoke_sft/adapter", pairs).decode()
    assert "</script><script>unsafe()" not in page and "/private/location" not in page
    encoded = re.search(r'id="config">(.*?)</script>', page).group(1)
    settings = json.loads(encoded)
    assert settings["recordings"] == pairs
    assert settings["adapter"] == "SFT test adapter"
    assert settings["model"] == "Qwen2.5-0.5B-Instruct"


def test_autumn_differences_intervals_and_gates_match_recorded_table():
    text = (ROOT / "docs/results/grpo_vs_baseline.md").read_text()
    table = text.split("## All fine-tuned conditions")[1].replace("**", "").replace("−", "-")
    rows = [line.strip("|").split("|") for line in table.splitlines() if line.startswith(("| SFT", "| GRPO"))]
    assert len(rows) == len(RESULTS) == 5
    for (name, epi, icare), row in zip(RESULTS, rows):
        assert row[0].strip().replace("GRPO (base start)", "GRPO · base") == name
        gates = row[4].split(" / ")
        for i, values in enumerate((epi, icare)):
            numbers = re.findall(r"[+-]\d+\.\d+", row[i + 1])
            assert [float(value) for value in numbers] == list(values[:3])
            assert gates[i].strip().startswith("PASSED" if values[3] else "REJECTED")
