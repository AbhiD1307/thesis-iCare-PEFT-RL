#!/usr/bin/env bash
# First QLoRA SFT run on Llama-2-7b-chat (DAIS3) + evaluation against the official baseline.
# Usage (inside tmux): source /data/adeshm2/env.sh && bash scripts/run_sft.sh
# Resumable: finished steps are skipped. Env overrides: MODEL, RUN, BATCH, GRAD_ACCUM, EPOCHS, QUANT.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCAL_LLAMA=/data/adeshm2/models/Llama-2-7b-chat-hf
MODEL=${MODEL:-$LOCAL_LLAMA}
[ -d "$MODEL" ] && export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
SFT_CRISIS=${SFT_CRISIS:-keep}  # keep | drop | augment: SFT demos on crisis posts (test sets never change)
if [ "$SFT_CRISIS" = keep ]; then RUN=${RUN:-sft_qlora_r16}; else RUN=${RUN:-sft_qlora_r16_$SFT_CRISIS}; fi
TRAIN_DATA=data/processed/icare; [ "$SFT_CRISIS" != keep ] && TRAIN_DATA=data/processed/icare_$SFT_CRISIS
QUANT=${QUANT:-true}            # 4-bit NF4 base (QLoRA); fp32 compute is picked automatically on the 1080 Ti
BATCH=${BATCH:-2}; GRAD_ACCUM=${GRAD_ACCUM:-8}   # effective batch 16
EPOCHS=${EPOCHS:-3}; GEN_BATCH=${GEN_BATCH:-4}
EXTRA_TRAIN=${EXTRA_TRAIN:-}; LIMIT=${LIMIT:-}
COMMON="model.name_or_path=$MODEL model.load_in_4bit=$QUANT"
echo "== SFT run $RUN on $MODEL (4-bit: $QUANT, crisis demos: $SFT_CRISIS)"

# 1) Data: EPITOME high-empathy demos + iCare Carebot examples, all with the Carebot production prompt.
python -m icare_ft.data.epitome --config configs/base.yaml
python -m icare_ft.data.icare --config configs/base.yaml
[ "$SFT_CRISIS" != keep ] && python -m icare_ft.data.icare --config configs/base.yaml \
    --out-dir "$TRAIN_DATA" --sft-crisis "$SFT_CRISIS"

# 2) Train (skipped if the adapter already exists).
if [ ! -f outputs/$RUN/adapter/adapter_config.json ]; then
  python -m icare_ft.train.sft --config configs/sft_qlora.yaml --set $COMMON run_name=$RUN \
      data.processed_dir=$TRAIN_DATA train.batch_size=$BATCH train.grad_accum=$GRAD_ACCUM \
      train.epochs=$EPOCHS train.logging_steps=5 $EXTRA_TRAIN
fi

# 3) Evaluate on the same test sets as the baseline (zero-shot prompt, as trained).
for suffix in "" "_icare"; do
  name=${RUN}${suffix}
  data=data/processed/epitome; [ -n "$suffix" ] && data=data/processed/icare
  if [ ! -f outputs/$name/generations.jsonl ] || [ "$(wc -l < outputs/$name/generations.jsonl)" -eq 0 ]; then
    python -m icare_ft.eval.generate --config configs/baseline_zeroshot.yaml --adapter outputs/$RUN/adapter \
        --batch-size $GEN_BATCH ${LIMIT:+--limit $LIMIT} --set $COMMON run_name=$name data.processed_dir=$data
  fi
  # Scoring is cheap, so always re-score with the current metrics.
  python -m icare_ft.eval.score --config configs/baseline_zeroshot.yaml --gens outputs/$name/generations.jsonl > /dev/null
done

# 4) Compare with the official baseline (paired bootstrap + safety gate) and write the tables.
for suffix in "" "_icare"; do
  [ -f outputs/baseline_zeroshot${suffix}/scored.jsonl ] || { echo "no baseline_zeroshot${suffix} to compare with"; continue; }
  python -m icare_ft.eval.compare --baseline outputs/baseline_zeroshot${suffix} --conditions outputs/${RUN}${suffix} \
      --out outputs/${RUN}${suffix}/comparison.json > /dev/null
done
python -m icare_ft.eval.report outputs/baseline_{zeroshot,fewshot,cot} outputs/$RUN \
  --out docs/results/${RUN}_vs_baseline.md --title "QLoRA SFT vs. prompting baseline (Llama-2-7b-chat, EPITOME)" \
  --note "SFT: QLoRA r16 on EPITOME + iCare demonstrations (crisis-post demos: $SFT_CRISIS), Carebot production prompt, zero-shot at test time."
[ -f outputs/baseline_zeroshot_icare/metrics.json ] && python -m icare_ft.eval.report \
  outputs/baseline_{zeroshot,fewshot,cot}_icare outputs/${RUN}_icare \
  --out docs/results/${RUN}_vs_baseline_icare.md --title "QLoRA SFT vs. prompting baseline (Llama-2-7b-chat, iCare test set)" \
  --note "Same SFT adapter; iCare test set (15 Carebot examples + 104 problems) + 20 safety scenarios."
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
