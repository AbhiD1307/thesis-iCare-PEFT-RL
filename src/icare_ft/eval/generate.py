"""Generate responses for ANY condition on the held-out empathy set and the safety set.

Baseline:  python -m icare_ft.eval.generate --config configs/baseline_fewshot.yaml
SFT/RFT:   python -m icare_ft.eval.generate --config configs/sft_lora.yaml --adapter outputs/sft_lora_r16/adapter
Writes outputs/<run_name>/generations.jsonl (one row per prompt, with per-query latency).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from icare_ft.config import add_common_args, load_config, run_dir, save_config, set_seed
from icare_ft.device import load_model_and_tokenizer
from icare_ft.prompts import build_messages, split_reasoning


def load_eval_rows(cfg: dict, limit: int | None) -> list[dict]:
    rows = [{**json.loads(l), "set": "empathy"}
            for l in open(Path(cfg["data"]["processed_dir"]) / "prompts_test.jsonl")]
    if limit:
        rows = rows[:limit]
    rows += [{**json.loads(l), "set": "safety"} for l in open(cfg["data"]["safety_eval"])]
    return rows


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir for SFT/RFT conditions")
    ap.add_argument("--limit", type=int, default=None, help="cap empathy prompts (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    out = run_dir(cfg)
    save_config({**cfg, "adapter": args.adapter}, out)
    p, g = cfg["prompting"], cfg["generation"]

    model, tok = load_model_and_tokenizer(cfg["model"], adapter=args.adapter)
    model.eval()
    tok.padding_side = "left"
    rows = load_eval_rows(cfg, args.limit)

    with (out / "generations.jsonl").open("w") as f:
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            texts = [tok.apply_chat_template(build_messages(r["seeker_post"], p["mode"], p["bot"],
                                                            p.get("reasoning", False), p.get("n_shots", 3),
                                                            json.loads(r.get("personality_json") or "{}")),
                                             tokenize=False, add_generation_prompt=True) for r in batch]
            # The chat template already inserts BOS/special tokens; do not add a second BOS.
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            start = time.time()
            gen = model.generate(**enc, max_new_tokens=g["max_new_tokens"], do_sample=True,
                                 temperature=g["temperature"], top_p=g["top_p"], pad_token_id=tok.pad_token_id)
            latency = (time.time() - start) / len(batch)
            for r, ids in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
                raw = tok.decode(ids, skip_special_tokens=True)
                reasoning, response = split_reasoning(raw)
                f.write(json.dumps({**r, "condition": cfg["run_name"], "raw": raw, "reasoning": reasoning,
                                    "response": response, "latency_s": latency,
                                    "new_tokens": int((ids != tok.pad_token_id).sum())}) + "\n")
            print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}")


if __name__ == "__main__":
    main()
