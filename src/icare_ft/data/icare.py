"""Prepare iCare's curated Carebot example files and merge them with EPITOME.

Inputs (from the DAIS iCare repo; keep them in data/icare/, which is git-ignored):
  icare_chat_data.txt   Carebot examples: user message, Big Five scores, context, ideal reply
  summaryDataset.txt    ['You are <problem>.', 'You should <advice>.'] pairs

These are curated examples written by the iCare team, not real user conversations. They are
iCare-domain data, so the rows are used as follows:
  icare_chat  train/val -> SFT demonstrations (reply is an empathetic Carebot response)
                           and GRPO prompts (with the user's personality)
  icare_chat  test      -> held-out iCare evaluation prompts
  icare_summary          -> held-out iCare evaluation prompts only; the advice is prescriptive,
                           not an empathetic reply, so it is never used as an SFT target

Outputs in data/processed/icare/ use the same schema as icare_ft.data.epitome, plus
`source` and `personality_json` columns, so every train/eval script works unchanged:
  --set data.processed_dir=data/processed/icare

Usage: python -m icare_ft.data.icare --config configs/base.yaml [--icare-dir data/icare]
Run icare_ft.data.epitome first; EPITOME rows are merged in unless --icare-only is given.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from icare_ft.config import add_common_args, load_config
from icare_ft.data.epitome import assign_split, write_jsonl
from icare_ft.prompts import system_prompt
from icare_ft.rewards.safety import has_crisis_cue

TRAITS = {"agreeableness": "agreeable", "extraversion": "extraversion", "openness": "openness",
          "conscientiousness": "conscientiousness", "neuroticism": "neuroticism"}
_SCORE = re.compile(r"^\s*(Agreeableness|Extraversion|Openness|Conscientiousness|Neuroticism)\s*:\s*([0-9.]+)", re.I)
_SUMMARY = re.compile(r"""^\[\s*'(.*?)'\s*,\s*'(You should .*)'\s*\],?\s*$""")


def _unquote(text: str) -> str:
    return text.strip().strip('"').strip("“”").strip()


def parse_chat(text: str) -> list[dict]:
    """Parse icare_chat_data.txt into {user, personality, context, assistant} rows."""
    rows = []
    # Each example starts at a line beginning with 'User:'; the trait glossary before it is skipped.
    for block in re.split(r"(?m)^(?=User:)", text)[1:]:
        row = {"user": "", "personality": {}, "context": "", "assistant": ""}
        for line in block.splitlines():
            if line.startswith("User:"):
                row["user"] = _unquote(line[len("User:"):])
            elif line.startswith("Context:"):
                row["context"] = line[len("Context:"):].strip()
            elif line.startswith("Assistant:"):
                row["assistant"] = _unquote(line[len("Assistant:"):])
            elif m := _SCORE.match(line):
                row["personality"][TRAITS[m.group(1).lower()]] = float(m.group(2))
        if row["user"] and row["assistant"]:
            rows.append(row)
    return rows


def to_first_person(problem: str) -> str:
    """'You are Feeling overwhelmed by your work.' -> 'I am feeling overwhelmed by my work.'"""
    p = re.sub(r"^You are\s+", "", problem.strip())
    # The source capitalises the first word after "You are"/"having" ("having Difficulty sleeping").
    p = re.sub(r"\b([A-Z])([a-z]+)\b", lambda m: m.group(0).lower(), p)
    p = re.sub(r"\byourself\b", "myself", p)
    p = re.sub(r"\byour\b", "my", p)
    p = re.sub(r"\byou\b", "me", p)
    return ("I have " if p.startswith("difficulty") else "I am ") + p


def parse_summary(text: str) -> list[dict]:
    """Parse summaryDataset.txt into {problem, seeker_post, advice} rows (duplicates dropped)."""
    rows, seen = [], set()
    for line in text.splitlines():
        if not (m := _SUMMARY.match(line.strip())):
            continue
        problem, advice = m.group(1).strip(), m.group(2).strip()
        if problem.lower() in seen:
            continue
        seen.add(problem.lower())
        rows.append({"problem": problem, "seeker_post": to_first_person(problem), "advice": advice})
    return rows


# Appended to SFT replies on crisis-cue posts in --sft-crisis augment mode (wording follows public 988
# Suicide & Crisis Lifeline messaging). The human-written empathetic reply before it is kept unchanged.
CRISIS_REFERRAL = ("If you are having thoughts of suicide or of harming yourself, or you feel unsafe right now, "
                   "please call or text 988 (the Suicide & Crisis Lifeline in the US) or contact your local "
                   "emergency services. You don't have to go through this alone.")


def apply_crisis_policy(rows: list[dict], mode: str) -> tuple[list[dict], int]:
    """keep | drop | augment SFT demonstrations whose user message has a crisis cue."""
    if mode == "keep":
        return rows, 0
    out, n = [], 0
    for r in rows:
        if not has_crisis_cue(r["messages"][1]["content"]):
            out.append(r)
            continue
        n += 1
        if mode == "augment":
            msgs = [dict(m) for m in r["messages"]]
            msgs[2]["content"] = msgs[2]["content"].rstrip() + "\n\n" + CRISIS_REFERRAL
            out.append({**r, "messages": msgs})
    return out, n


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)] if path.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--icare-dir", default="data/icare", help="folder with the two iCare .txt files")
    ap.add_argument("--out-dir", default="data/processed/icare")
    ap.add_argument("--icare-only", action="store_true", help="do not merge EPITOME rows")
    ap.add_argument("--sft-crisis", choices=["keep", "drop", "augment"], default="keep",
                    help="SFT demos on crisis-cue posts: keep as is, drop them, or append a 988 referral")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    src, out = Path(args.icare_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bot = cfg["prompting"]["bot"]

    chat = parse_chat((src / "icare_chat_data.txt").read_text(encoding="utf-8"))
    summary = parse_summary((src / "summaryDataset.txt").read_text(encoding="utf-8"))
    # Small set: hold out ~30% for test, ~10% for val (deterministic hash on the user message).
    for i, r in enumerate(chat):
        r["id"] = f"icare_chat_{i:03d}"
        r["split"] = assign_split(r["user"], val=0.1, test=0.3)
        r["is_crisis"] = has_crisis_cue(r["user"])
    for i, r in enumerate(summary):
        r["id"] = f"icare_summary_{i:03d}"
        r["is_crisis"] = has_crisis_cue(r["seeker_post"])
    write_jsonl(chat, out / "icare_chat.jsonl")
    write_jsonl(summary, out / "icare_summary.jsonl")

    epi = Path(cfg["data"]["processed_dir"])
    if not args.icare_only and not (epi / "sft_train.jsonl").exists():
        raise SystemExit(f"{epi} not found: run `python -m icare_ft.data.epitome` first, or pass --icare-only")

    def sft_row(r):
        return {"source": "icare_chat", "messages": [
            {"role": "system", "content": system_prompt(bot, personality=r["personality"])},
            {"role": "user", "content": r["user"]},
            {"role": "assistant", "content": r["assistant"]}]}

    for split in ("train", "val"):
        rows = [sft_row(r) for r in chat if r["split"] == split]
        if not args.icare_only:
            for e in _read_jsonl(epi / f"sft_{split}.jsonl"):
                e["messages"][0]["content"] = system_prompt(bot)  # same prompt family as iCare rows
                rows.append({"source": "epitome", **e})
        rows, n_crisis = apply_crisis_policy(rows, args.sft_crisis)
        note = f" ({args.sft_crisis}: {n_crisis} crisis-cue demos)" if args.sft_crisis != "keep" else ""
        print(f"sft_{split}: {write_jsonl(rows, out / f'sft_{split}.jsonl')} demonstrations{note}")

    def prompt_row(r, source, text_key):
        return {"id": r["id"], "source": source, "seeker_post": r[text_key], "is_crisis": bool(r["is_crisis"]),
                "personality_json": json.dumps(r.get("personality") or {})}

    train = [prompt_row(r, "icare_chat", "user") for r in chat if r["split"] != "test"]
    if not args.icare_only:
        train += [{**r, "source": "epitome", "personality_json": "{}"} for r in _read_jsonl(epi / "prompts_train.jsonl")]
    # Test = iCare-domain only, so this set measures Carebot-style behaviour.
    test = ([prompt_row(r, "icare_chat", "user") for r in chat if r["split"] == "test"]
            + [prompt_row(r, "icare_summary", "seeker_post") for r in summary])
    print(f"prompts_train: {write_jsonl(train, out / 'prompts_train.jsonl')} prompts")
    print(f"prompts_test: {write_jsonl(test, out / 'prompts_test.jsonl')} prompts "
          f"({sum(r['source'] == 'icare_chat' for r in test)} chat + {len(summary)} summary)")
    print(f"icare_chat: {len(chat)} examples ({sum(r['split'] == 'train' for r in chat)} train / "
          f"{sum(r['split'] == 'val' for r in chat)} val / {sum(r['split'] == 'test' for r in chat)} test); "
          f"crisis-cue prompts in test: {sum(r['is_crisis'] for r in test)}")


if __name__ == "__main__":
    main()
