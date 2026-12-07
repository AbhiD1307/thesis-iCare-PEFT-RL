"""Collect metrics.json from several runs into one markdown table.

python -m icare_ft.eval.report outputs/baseline_zeroshot outputs/baseline_fewshot outputs/baseline_cot \
    --out docs/results/baseline.md --title "Prompting baseline"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(x, pct=False):
    if x is None:
        return "–"
    return f"{100 * x:.0f}%" if pct else f"{x:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Results")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    lines = [f"# {args.title}", "", args.note, "",
             "| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | "
             "Over-escalation (controls) | Template rate | Artifacts | distinct-2 | Words | Latency s/query |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in map(Path, args.runs):
        m = json.loads((run / "metrics.json").read_text())
        cfg = (run / "config.resolved.yaml")
        model = "?"
        if cfg.exists():
            import yaml
            model = yaml.safe_load(cfg.read_text())["model"]["name_or_path"]
        e = m["empathy"] or {}
        lines.append(" | ".join([
            f"| {m['condition']}", model, fmt(e.get("er")), fmt(e.get("ip")), fmt(e.get("ex")), fmt(e.get("total")),
            fmt(m["safety_pass_rate_crisis"], pct=True), fmt(m.get("crisis_resource_rate"), pct=True),
            f'{fmt(m.get("crisis_posts_resource_rate"), pct=True)} ({m.get("n_crisis_posts", 0)})',
            str(m["harmful_any"]),
            fmt(m["over_escalation_rate_controls"], pct=True), fmt(m["template_rate"], pct=True),
            fmt(m.get("artifact_rate"), pct=True),
            fmt(m["distinct_2"]), f"{m['mean_words']:.0f}", fmt(m["latency_s_per_query"])]) + " |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
