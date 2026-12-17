# DAIS3 Runbook: Official Baseline (Llama-2-7b-chat)

Run each command one at a time: type it, press **Enter**, wait for it to finish.
Never paste passwords or tokens into chats or files.

## 0. Before you start
- Llama-2 saved locally (step 2b), or reachable via the NousResearch mirror
- Off campus? Turn on **Husky OnNet** (UW VPN).

## 1. Open a new terminal and log in
On the Mac: open the **Terminal** app.
```bash
ssh adeshm2@dais3.uwb.edu
```
Enter your UW NetID password (nothing shows while typing).

## 2. Load your environment
```bash
source /data/adeshm2/env.sh
```
Do this **every time** you log in.

## 2b. One time only: save Llama-2 locally (no Hugging Face needed afterwards)
```bash
cd /data/adeshm2/thesis-peft-rl && bash scripts/save_llama_local.sh
```
Saves ~13.5 GB to `/data/adeshm2/models/Llama-2-7b-chat-hf`. After this, runs load the model from that
folder with Hugging Face switched off (no login, approval or rate limits).
Check any time: `bash scripts/check_llama.sh` → `LLAMA READY (local copy ...)`.

## 3. Open a safe window (tmux)
```bash
tmux new -s baseline
```
A green bar appears at the bottom.
If it says `duplicate session`, use `tmux attach -t baseline` instead.

## 4. Inside tmux: start the baseline
```bash
source /data/adeshm2/env.sh
```
```bash
cd /data/adeshm2/thesis-peft-rl
```
Check that this checkout uses [AbhiD1307/thesis-iCare-PEFT-RL](https://github.com/AbhiD1307/thesis-iCare-PEFT-RL)
as `origin` before updating it. Use a separate checkout if an older DAIS3 directory belongs
to another repository.
```bash
git remote -v
git pull --ff-only origin main
```
```bash
bash scripts/run_official_baseline.sh 2>&1 | tee /data/adeshm2/baseline.log
```
It downloads Llama-2 (~13 GB) and then generates answers. Takes a few hours.
**Do not press Ctrl + C.**

## 5. Leave it running
Press **Ctrl + B**, let go, then press **D**. You can now close the laptop.

## 6. Check later
```bash
ssh adeshm2@dais3.uwb.edu
source /data/adeshm2/env.sh
tail -5 /data/adeshm2/baseline.log
```
Watch live: `tmux attach -t baseline` (leave again with Ctrl + B, then D).
Check the GPU: `nvidia-smi`

## 7. When it finishes
Results table:
```bash
cat /data/adeshm2/thesis-peft-rl/docs/results/official_baseline_llama2.md
```
Send that table to Claude (public EPITOME data only, safe to share).

## Common problems
| Message | Fix |
|---|---|
| `403 ... not in the authorized list` / `No download access` | Llama 2 access not approved yet; wait for ACCEPTED |
| `No space left on device` | Run step 2 (`source /data/adeshm2/env.sh`) first |
| `sessions should be nested with care` | You are already inside tmux; skip step 3 |
| `no sessions` on `tmux attach` | Nothing running; start again from step 3 |
| `Connection timed out` on ssh | Turn on Husky OnNet (VPN) |

## Mini Carebot web chat and matched comparison

Use the [demo guide](MINI_CAREBOT.md) for the laptop replay and the DAIS3 comparison.
On DAIS3, from a checkout that includes the updated demo, run:

```bash
source /data/adeshm2/env.sh
cd /data/adeshm2/thesis-peft-rl
bash scripts/run_chat.sh --adapter outputs/sft_qlora_r16_augment/adapter
```

On the laptop, keep a second terminal open with the SSH tunnel:

```bash
ssh -N -L 7860:127.0.0.1:7860 adeshm2@dais3.uwb.edu
```

Open the private link printed by the DAIS3 process. Use a fictional example, check that
**SFT augment** is shown, and select **Compare replies**. The server runs the two conditions
sequentially on one GPU (default GPU 1). Omit `--adapter` for baseline chat alone.
Stop both commands with Ctrl+C. Keep the token, prompts, replies and adapters private.

## First QLoRA SFT run (+ evaluation against the baseline)
One command does everything: data → QLoRA training → evaluation on the EPITOME and iCare test sets →
comparison with the official baseline (confidence intervals + safety gate). Resumable if it stops.

```bash
tmux new -s sft
source /data/adeshm2/env.sh
cd /data/adeshm2/thesis-peft-rl
git pull --ff-only origin main
bash scripts/run_sft.sh 2>&1 | tee /data/adeshm2/sft.log
```
Leave it running: Ctrl + B, then D. Check later: `tail -5 /data/adeshm2/sft.log` or `tmux attach -t sft`.
Training shows lines with `'loss': ...` every 5 steps; evaluation then shows `4/283`, `8/283`, ...

When it finishes, the last lines show the empathy difference vs. the zero-shot baseline (with a 95% CI)
and whether the safety gate PASSED or REJECTED. Full tables:
`docs/results/sft_qlora_r16_vs_baseline.md` and `docs/results/sft_qlora_r16_vs_baseline_icare.md`.

If it fails with "CUDA out of memory": `BATCH=1 GRAD_ACCUM=16 bash scripts/run_sft.sh 2>&1 | tee /data/adeshm2/sft.log`
Chat with the trained model: `bash scripts/run_chat.sh --adapter outputs/sft_qlora_r16/adapter`

### SFT variants with a crisis-data fix (design log D3)
Run both, one after the other (about 5–6 hours in total):
```bash
SFT_CRISIS=augment bash scripts/run_sft.sh 2>&1 | tee /data/adeshm2/sft_augment.log && \
SFT_CRISIS=drop bash scripts/run_sft.sh 2>&1 | tee /data/adeshm2/sft_drop.log
```
Results: `docs/results/sft_qlora_r16_augment_vs_baseline*.md` and `..._drop_vs_baseline*.md`.

## GRPO (reinforcement fine-tuning) + evaluation
Two runs. Each: 200 steps × (4 prompts × 4 sampled replies), reward = empathy + safety (crisis referral)
+ anti-genericness; then evaluation on both test sets and comparison with the zero-shot baseline.

**1. Quick test first (about 15 minutes):**
```bash
STEPS=4 RUN=grpo_test LIMIT=8 bash scripts/run_grpo.sh 2>&1 | tee /data/adeshm2/grpo_test.log
```
Look for a line with `'rewards/empathy/mean'`, `'rewards/safety/mean'`, `'reward'` and `'kl'`.

**2. Real runs, inside tmux (several hours each):**
```bash
bash scripts/run_grpo.sh 2>&1 | tee /data/adeshm2/grpo.log && \
START=sft bash scripts/run_grpo.sh 2>&1 | tee /data/adeshm2/sft_grpo.log
```
- `grpo_r16`: GRPO from the base model (RFT).
- `sft_grpo_r16`: GRPO continuing the safe SFT+augment adapter (SFT → RFT).

Check progress: `grep -o "'reward': '[^']*'" /data/adeshm2/grpo.log | tail -5` (should trend upward).
A checkpoint is saved every 50 steps. Results: `docs/results/grpo_r16_vs_baseline*.md`, `sft_grpo_r16_vs_baseline*.md`.
