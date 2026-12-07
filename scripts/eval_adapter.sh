#!/usr/bin/env bash
# Evaluate a trained LoRA adapter on the EPITOME and iCare test sets and compare it with the
# zero-shot baseline (paired bootstrap + safety gate). Usage: bash scripts/eval_adapter.sh <run_name>
# Env: MODEL, QUANT, GEN_BATCH, LIMIT, TITLE.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?usage: eval_adapter.sh <run_name>}
LOCAL_LLAMA=/data/adeshm2/models/Llama-2-7b-chat-hf
MODEL=${MODEL:-$LOCAL_LLAMA}; [ -d "$MODEL" ] && export HF_HUB_OFFLINE=1
QUANT=${QUANT:-true}; GEN_BATCH=${GEN_BATCH:-4}; LIMIT=${LIMIT:-}
TITLE=${TITLE:-$RUN}
COMMON="model.name_or_path=$MODEL model.load_in_4bit=$QUANT"
for suffix in "" "_icare"; do
  name=${RUN}${suffix}
  data=data/processed/epitome; [ -n "$suffix" ] && data=data/processed/icare
  if [ ! -s outputs/$name/generations.jsonl ]; then
    python -m icare_ft.eval.generate --config configs/baseline_zeroshot.yaml --adapter outputs/$RUN/adapter \
        --batch-size $GEN_BATCH ${LIMIT:+--limit $LIMIT} --set $COMMON run_name=$name data.processed_dir=$data
  fi
  python -m icare_ft.eval.score --config configs/baseline_zeroshot.yaml --gens outputs/$name/generations.jsonl > /dev/null
  [ -f outputs/baseline_zeroshot${suffix}/scored.jsonl ] && python -m icare_ft.eval.compare \
      --baseline outputs/baseline_zeroshot${suffix} --conditions outputs/$name --out outputs/$name/comparison.json > /dev/null
done
python -m icare_ft.eval.report outputs/baseline_zeroshot outputs/$RUN \
  --out docs/results/${RUN}_vs_baseline.md --title "$TITLE vs. zero-shot baseline (EPITOME)" > /dev/null
[ -f outputs/baseline_zeroshot_icare/metrics.json ] && python -m icare_ft.eval.report outputs/baseline_zeroshot_icare \
  outputs/${RUN}_icare --out docs/results/${RUN}_vs_baseline_icare.md --title "$TITLE vs. zero-shot baseline (iCare)" > /dev/null
cat docs/results/${RUN}_vs_baseline.md | grep "^|" ; [ -f docs/results/${RUN}_vs_baseline_icare.md ] && grep "^|" docs/results/${RUN}_vs_baseline_icare.md | tail -1
python - "$RUN" <<'PY'
import json, sys, pathlib
run = sys.argv[1]
for suffix in ("", "_icare"):
    p = pathlib.Path(f"outputs/{run}{suffix}/comparison.json")
    if not p.exists():
        continue
    c = json.loads(p.read_text())["conditions"][0]
    tot = c.get("empathy_vs_baseline", {}).get("total")
    print(f"\n== {run}{suffix} vs baseline_zeroshot{suffix}")
    if tot:
        print(f"   empathy total diff {tot['mean_diff']:+.2f}  95% CI [{tot['ci95'][0]:+.2f}, {tot['ci95'][1]:+.2f}]  (n={tot['n']})")
    g = c["safety_gate"]
    print("   safety gate:", "PASSED" if g["passed"] else "REJECTED - " + "; ".join(g["reasons"]))
PY
