"""EPITOME-style empathy scorer.

A cross-encoder (default roberta-base) over "seeker_post </s> response" with three 3-way heads:
Emotional Reactions (ER), Interpretations (IP), Explorations (EX), levels 0/1/2
(Sharma et al., 2020). This is a simplification of the original bi-encoder + rationale model;
report its per-mechanism test accuracy / macro-F1 in the thesis so readers know how much to
trust the reward and the empathy metric.

Train:  python -m icare_ft.rewards.epitome_classifier --config configs/epitome_classifier.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from icare_ft.config import add_common_args, load_config, set_seed
from icare_ft.device import best_device

MECHS = ("er", "ip", "ex")


class EpitomeModel(nn.Module):
    def __init__(self, encoder_name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({m: nn.Linear(h, 3) for m in MECHS})

    def forward(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        cls = self.dropout(cls)
        return {m: head(cls) for m, head in self.heads.items()}


class EmpathyScorer:
    """Loads a trained classifier; `score()` returns expected level per mechanism (0-2) and total (0-6)."""

    def __init__(self, path: str | Path, device: str | None = None, max_length: int = 384):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        self.device = device or best_device()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = EpitomeModel(meta["encoder"])
        self.model.load_state_dict(torch.load(path / "heads_and_encoder.pt", map_location="cpu"))
        self.model.to(self.device).eval()
        self.max_length = max_length

    @torch.no_grad()
    def score(self, seeker_posts: list[str], responses: list[str], batch_size: int = 32) -> list[dict]:
        out = []
        levels = torch.arange(3, dtype=torch.float32, device=self.device)
        for i in range(0, len(responses), batch_size):
            enc = self.tok(seeker_posts[i:i + batch_size], responses[i:i + batch_size], truncation=True,
                           max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(enc["input_ids"], enc["attention_mask"])
            # Expected level (soft) is a smoother reward than argmax.
            exp = {m: (logits[m].softmax(-1) * levels).sum(-1).tolist() for m in MECHS}
            for j in range(len(exp["er"])):
                row = {m: exp[m][j] for m in MECHS}
                row["total"] = sum(row.values())
                out.append(row)
        return out


def _batches(rows, tok, bs, max_length, shuffle, gen=None):
    idx = torch.randperm(len(rows), generator=gen).tolist() if shuffle else list(range(len(rows)))
    for i in range(0, len(idx), bs):
        b = [rows[k] for k in idx[i:i + bs]]
        enc = tok([r["seeker_post"] for r in b], [r["response_post"] for r in b], truncation=True,
                  max_length=max_length, padding=True, return_tensors="pt")
        labels = {m: torch.tensor([int(r[m]) for r in b]) for m in MECHS}
        yield enc, labels


def evaluate(model, rows, tok, bs, max_length, device) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    model.eval()
    preds, gold = {m: [] for m in MECHS}, {m: [] for m in MECHS}
    with torch.no_grad():
        for enc, labels in _batches(rows, tok, bs, max_length, shuffle=False):
            logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            for m in MECHS:
                preds[m] += logits[m].argmax(-1).tolist()
                gold[m] += labels[m].tolist()
    return {m: {"acc": accuracy_score(gold[m], preds[m]),
                "macro_f1": f1_score(gold[m], preds[m], average="macro")} for m in MECHS}


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    c = cfg["classifier"]
    device = best_device()

    rows = [json.loads(l) for l in open(Path(cfg["data"]["processed_dir"]) / "pairs.jsonl")]
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    tok = AutoTokenizer.from_pretrained(c["encoder"])
    model = EpitomeModel(c["encoder"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"])
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(cfg["seed"])
    out_dir = Path(cfg["empathy_classifier"]["path"])
    out_dir.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(c["epochs"]):
        model.train()
        for step, (enc, labels) in enumerate(_batches(split["train"], tok, c["batch_size"], c["max_length"], True, gen)):
            logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            loss = sum(loss_fn(logits[m], labels[m].to(device)) for m in MECHS)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.3f}")
        val = evaluate(model, split["val"], tok, c["batch_size"], c["max_length"], device)
        mean_f1 = sum(v["macro_f1"] for v in val.values()) / 3
        print(f"epoch {epoch} val {json.dumps(val)}")
        if mean_f1 > best:
            best = mean_f1
            torch.save(model.state_dict(), out_dir / "heads_and_encoder.pt")
            tok.save_pretrained(out_dir)
            (out_dir / "meta.json").write_text(json.dumps({"encoder": c["encoder"], "val": val}, indent=2))

    model.load_state_dict(torch.load(out_dir / "heads_and_encoder.pt", map_location="cpu"))
    test = evaluate(model.to(device), split["test"], tok, c["batch_size"], c["max_length"], device)
    meta = json.loads((out_dir / "meta.json").read_text())
    meta["test"] = test
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"test {json.dumps(test, indent=2)}")


if __name__ == "__main__":
    main()
