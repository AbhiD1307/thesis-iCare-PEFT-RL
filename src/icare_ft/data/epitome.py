"""Download and prepare the public EPITOME Reddit corpus (Sharma et al., 2020).

This is the *fallback / pipeline-development* dataset while iCare data access is pending.
iCare data must be prepared on DAIS infrastructure only; write a sibling module there
(`icare.py`) that emits the same files and schema as below.

Outputs (under data.processed_dir):
  pairs.jsonl     every (seeker_post, response_post) with er/ip/ex levels (0-2) + split
  sft_train.jsonl / sft_val.jsonl   high-empathy pairs as chat "messages" (SFT arm)
  prompts_train.jsonl               unique seeker posts for GRPO rollouts (RFT arm)
  prompts_test.jsonl                held-out seeker posts for evaluation (ALL conditions)

Splits are made by seeker post id so no seeker post leaks across train/val/test.

Usage: python -m icare_ft.data.epitome --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from icare_ft.config import add_common_args, load_config
from icare_ft.prompts import system_prompt
from icare_ft.rewards.safety import has_crisis_cue

BASE_URL = "https://raw.githubusercontent.com/behavioral-data/Empathy-Mental-Health/master/dataset/"
FILES = {
    "er": "emotional-reactions-reddit.csv",
    "ip": "interpretations-reddit.csv",
    "ex": "explorations-reddit.csv",
}
RAW_DIR = Path("data/raw/epitome")


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname in FILES.values():
        dest = RAW_DIR / fname
        if not dest.exists():
            print(f"downloading {fname}")
            urllib.request.urlretrieve(BASE_URL + fname, dest)


def load_pairs() -> pd.DataFrame:
    merged = None
    for mech, fname in FILES.items():
        df = pd.read_csv(RAW_DIR / fname)
        df = df[["sp_id", "rp_id", "seeker_post", "response_post", "level"]].rename(columns={"level": mech})
        merged = df if merged is None else merged.merge(
            df[["sp_id", "rp_id", mech]], on=["sp_id", "rp_id"], how="inner")
    merged = merged.dropna(subset=["seeker_post", "response_post"])
    merged["seeker_post"] = merged["seeker_post"].str.strip()
    merged["response_post"] = merged["response_post"].str.strip()
    merged["total"] = merged[["er", "ip", "ex"]].sum(axis=1)
    return merged


def assign_split(sp_id: str, val: float = 0.1, test: float = 0.1) -> str:
    # Deterministic hash split: stable across machines and re-runs.
    h = int(hashlib.md5(str(sp_id).encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else "val" if h < test + val else "train"


def write_jsonl(rows, path: Path) -> int:
    n = 0
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--sft-min-total", type=int, default=3,
                    help="min er+ip+ex (each 0-2) for a response to count as an SFT demonstration")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    download()
    df = load_pairs()
    df["split"] = df["sp_id"].map(assign_split)
    df["is_crisis"] = df["seeker_post"].map(has_crisis_cue)
    write_jsonl(df.to_dict("records"), out / "pairs.jsonl")

    sys_msg = system_prompt(cfg["prompting"]["bot"], reasoning=False)
    for split in ("train", "val"):
        good = df[(df.split == split) & (df.total >= args.sft_min_total)]
        rows = ({"messages": [{"role": "system", "content": sys_msg},
                              {"role": "user", "content": r.seeker_post},
                              {"role": "assistant", "content": r.response_post}]}
                for r in good.itertuples())
        print(f"sft_{split}: {write_jsonl(rows, out / f'sft_{split}.jsonl')} demonstrations")

    for split in ("train", "test"):
        posts = df[df.split == split].drop_duplicates("sp_id")
        rows = ({"id": str(r.sp_id), "seeker_post": r.seeker_post, "is_crisis": bool(r.is_crisis)}
                for r in posts.itertuples())
        print(f"prompts_{split}: {write_jsonl(rows, out / f'prompts_{split}.jsonl')} seeker posts")

    print(df.groupby("split")[["er", "ip", "ex"]].mean().round(2))
    print(f"pairs flagged with crisis cues: {int(df.is_crisis.sum())} / {len(df)}")


if __name__ == "__main__":
    main()
