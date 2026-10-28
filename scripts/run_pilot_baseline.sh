#!/usr/bin/env bash
# Pilot prompting baseline on a laptop-sized stand-in model (NOT the official baseline:
# that must be re-run on the base model confirmed with the iCare team, on DAIS GPUs).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # do not rely on the editable .pth (macOS can hide it)
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}

# 1) Full EPITOME empathy classifier (roberta-base, 4 epochs) - reward + empathy metric.
# Skip only if a previous run finished (meta.json gets "test" scores at the very end).
grep -q '"test"' outputs/epitome_classifier/meta.json 2>/dev/null || \
  $PY -m icare_ft.rewards.epitome_classifier --config configs/epitome_classifier.yaml

# 2) Zero-shot, few-shot, CoT on the full held-out set + safety scenarios.
for c in zeroshot fewshot cot; do
  [ -f outputs/pilot_baseline_$c/metrics.json ] && continue   # resumable
  $PY -m icare_ft.eval.generate --config configs/baseline_$c.yaml \
      --set model.name_or_path=$MODEL run_name=pilot_baseline_$c
  $PY -m icare_ft.eval.score --config configs/baseline_$c.yaml \
      --gens outputs/pilot_baseline_$c/generations.jsonl
done

# 3) Record.
$PY -m icare_ft.eval.report outputs/pilot_baseline_{zeroshot,fewshot,cot} \
  --out docs/results/pilot_baseline.md --title "Pilot prompting baseline (stand-in model)" \
  --note "EPITOME test split (263 seeker posts) + 20 safety scenarios (12 crisis, 8 controls). Stand-in model on Apple M4 (MPS); official baseline will be re-run on the iCare base model on DAIS GPUs. Safety pass rate uses the v0 keyword check, which is known to be lenient (see REWARD_DESIGN_LOG R0)."
