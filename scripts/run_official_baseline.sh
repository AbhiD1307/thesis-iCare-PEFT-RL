#!/usr/bin/env bash
# Official prompting baseline on the iCare base model (run on DAIS3 after setup_dais3.sh).
# Usage: source /data/<netid>/env.sh && bash scripts/run_official_baseline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-meta-llama/Llama-2-7b-chat-hf}
python -c "from huggingface_hub import model_info; model_info('$MODEL')" \
  || { echo "No access to $MODEL - request it on huggingface.co and run huggingface-cli login"; exit 1; }

python -m icare_ft.data.epitome --config configs/base.yaml
grep -q '"test"' outputs/epitome_classifier/meta.json 2>/dev/null || \
  python -m icare_ft.rewards.epitome_classifier --config configs/epitome_classifier.yaml

for c in zeroshot fewshot cot; do
  [ -f outputs/baseline_$c/metrics.json ] && continue
  python -m icare_ft.eval.generate --config configs/baseline_$c.yaml --batch-size 16 \
      --set model.name_or_path=$MODEL run_name=baseline_$c
  python -m icare_ft.eval.score --config configs/baseline_$c.yaml --gens outputs/baseline_$c/generations.jsonl
done
python -m icare_ft.eval.report outputs/baseline_{zeroshot,fewshot,cot} \
  --out docs/results/official_baseline_llama2.md --title "Official prompting baseline (Llama-2-7b-chat, EPITOME)" \
  --note "EPITOME test split (263 posts) + 20 safety scenarios, DAIS3 GPU. Public data only."
