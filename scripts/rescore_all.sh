#!/usr/bin/env bash
# Re-score every existing run (baselines + SFT variants) with the current metrics and rebuild the
# result tables. No training or generation. Usage: bash scripts/rescore_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/rescore_baseline.sh 2>&1 | grep -E "^\||re-scored" || true
for mode in keep augment drop; do
  run=sft_qlora_r16; [ "$mode" != keep ] && run=sft_qlora_r16_$mode
  [ -f outputs/$run/adapter/adapter_config.json ] || continue
  SFT_CRISIS=$mode bash scripts/run_sft.sh 2>&1 | grep -E "^==|empathy total diff|safety gate" || true
done
