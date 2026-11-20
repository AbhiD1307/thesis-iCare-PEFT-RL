#!/usr/bin/env bash
# Copy this repo's main branch to DAIS's iCare repo, branch abhishek/thesis-peft-rl
# (project files at the branch root). Run after `git push`.
# Usage: bash scripts/sync_to_icare.sh
set -euo pipefail
cd "$(dirname "$0")/.."
git push https://github.com/DrDongSi/icare.git main:abhishek/thesis-peft-rl
echo "iCare branch abhishek/thesis-peft-rl now at $(git rev-parse --short main)"
