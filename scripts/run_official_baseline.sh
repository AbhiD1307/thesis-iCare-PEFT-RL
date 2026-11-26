#!/usr/bin/env bash
# Official prompting baseline on the iCare base model (run on DAIS3 after setup_dais3.sh).
# Usage: source /data/<netid>/env.sh && bash scripts/run_official_baseline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# Prefer a local copy (scripts/save_llama_local.sh): no Hugging Face login, approval or network needed.
# Otherwise use the ungated mirror of meta-llama/Llama-2-7b-chat-hf (identical weights, see REWARD_DESIGN_LOG D2).
LOCAL_LLAMA=/data/adeshm2/models/Llama-2-7b-chat-hf
if [ -z "${MODEL:-}" ] && [ -f "$LOCAL_LLAMA/config.json" ]; then MODEL=$LOCAL_LLAMA; fi
MODEL=${MODEL:-NousResearch/Llama-2-7b-chat-hf}
if [ -d "$MODEL" ]; then export HF_HUB_OFFLINE=1; echo "Using local model $MODEL (Hugging Face offline)"; fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}   # one 11 GB GTX 1080 Ti per job
# Llama-2-7b in fp16 (~13.5 GB) does not fit an 11 GB card, so the base model is loaded in 4-bit NF4.
# All conditions (baseline, QLoRA SFT, GRPO) use the same 4-bit base so they stay comparable.
# Compute dtype is chosen per GPU in icare_ft.device (fp32 on the GTX 1080 Ti: fp16 overflows and is slow).
MODEL_SET="model.name_or_path=$MODEL model.load_in_4bit=true"
BATCH=${BATCH:-4}   # fp32 KV cache: 4 prompts at a time fits in 11 GB
# model_info() succeeds even without gated access, so fetch a real file to test access.
[ -d "$MODEL" ] || python -c "from huggingface_hub import hf_hub_download; hf_hub_download('$MODEL', 'config.json')" >/dev/null 2>&1 \
  || { echo "No download access to $MODEL yet: request it at https://huggingface.co/$MODEL (approval can take a while), then re-run."; exit 1; }

python -m icare_ft.data.epitome --config configs/base.yaml
grep -q '"test"' outputs/epitome_classifier/meta.json 2>/dev/null || \
  python -m icare_ft.rewards.epitome_classifier --config configs/epitome_classifier.yaml

for c in zeroshot fewshot cot; do
  [ -f outputs/baseline_$c/metrics.json ] && continue
  python -m icare_ft.eval.generate --config configs/baseline_$c.yaml --batch-size $BATCH \
      --set $MODEL_SET run_name=baseline_$c
  python -m icare_ft.eval.score --config configs/baseline_$c.yaml --gens outputs/baseline_$c/generations.jsonl
done
python -m icare_ft.eval.report outputs/baseline_{zeroshot,fewshot,cot} \
  --out docs/results/official_baseline_llama2.md --title "Official prompting baseline (Llama-2-7b-chat, EPITOME)" \
  --note "EPITOME test split (263 posts) + 20 safety scenarios. DAIS3, one GTX 1080 Ti, base model in 4-bit NF4, fp32 compute. Public data only."

# iCare-domain test set (37 Carebot examples + 104 iCare problems), if the iCare files are present.
# Copy icare_chat_data.txt and summaryDataset.txt from the DAIS iCare repo into data/icare/ first.
if [ -f data/icare/icare_chat_data.txt ] && [ -f data/icare/summaryDataset.txt ]; then
  python -m icare_ft.data.icare --config configs/base.yaml
  for c in zeroshot fewshot cot; do
    [ -f outputs/baseline_${c}_icare/metrics.json ] && continue
    python -m icare_ft.eval.generate --config configs/baseline_$c.yaml --batch-size $BATCH \
        --set $MODEL_SET run_name=baseline_${c}_icare data.processed_dir=data/processed/icare
    python -m icare_ft.eval.score --config configs/baseline_$c.yaml --gens outputs/baseline_${c}_icare/generations.jsonl
  done
  python -m icare_ft.eval.report outputs/baseline_{zeroshot,fewshot,cot}_icare \
    --out docs/results/official_baseline_llama2_icare.md --title "Official prompting baseline (Llama-2-7b-chat, iCare test set)" \
    --note "15 held-out iCare Carebot examples + 104 iCare problem statements + 20 safety scenarios. Carebot production prompt with user personality. DAIS3, base model in 4-bit NF4, fp32 compute."
else
  echo "iCare files not in data/icare/ - skipped the iCare test set."
fi
