#!/usr/bin/env bash
# Re-score existing baseline generations with the current metrics (no new generation) and
# rebuild the result tables. Usage: bash scripts/rescore_baseline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for c in zeroshot fewshot cot; do
  for suffix in "" "_icare"; do
    run=outputs/baseline_${c}${suffix}
    [ -f "$run/generations.jsonl" ] || continue
    python -m icare_ft.eval.score --config configs/baseline_$c.yaml --gens "$run/generations.jsonl" >/dev/null
    echo "re-scored $run"
  done
done
python -m icare_ft.eval.report outputs/baseline_{zeroshot,fewshot,cot} \
  --out docs/results/official_baseline_llama2.md --title "Official prompting baseline (Llama-2-7b-chat, EPITOME)" \
  --note "EPITOME test split (263 posts) + 20 safety scenarios. DAIS3, one GTX 1080 Ti, base model in 4-bit NF4, fp32 compute. Public data only."
[ -f outputs/baseline_zeroshot_icare/metrics.json ] && python -m icare_ft.eval.report outputs/baseline_{zeroshot,fewshot,cot}_icare \
  --out docs/results/official_baseline_llama2_icare.md --title "Official prompting baseline (Llama-2-7b-chat, iCare test set)" \
  --note "15 held-out iCare Carebot examples + 104 iCare problem statements + 20 safety scenarios. Carebot production prompt with user personality. DAIS3, base model in 4-bit NF4, fp32 compute."
