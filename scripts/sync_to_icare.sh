#!/usr/bin/env bash
# Copy the latest commits from this repo (AbhiD1307/thesis-iCare-PEFT-RL, main) into
# DAIS's iCare repo: branch abhishek/peft-rl, folder thesis-peft-rl/. Run after `git push`.
# Usage: bash scripts/sync_to_icare.sh
set -euo pipefail
SRC=https://github.com/AbhiD1307/thesis-iCare-PEFT-RL.git
DST=https://github.com/DrDongSi/icare.git
BRANCH=abhishek/peft-rl
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git clone -q --branch "$BRANCH" "$DST" "$TMP"
cd "$TMP"
git subtree pull -q --prefix=thesis-peft-rl "$SRC" main -m "Sync thesis-peft-rl from AbhiD1307/thesis-iCare-PEFT-RL"
git push -q origin "$BRANCH"
echo "iCare branch $BRANCH now at $(git rev-parse --short HEAD)"
