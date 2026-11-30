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
```bash
git pull
```
(Username `AbhiD1307`, password = your GitHub token. This pulls the iCare repo branch `abhishek/thesis-peft-rl`.)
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

## Mini Carebot web chat (demo)
Chat with Llama-2 + Carebot's production prompt in your browser. Research demo only; nothing is saved.

**On DAIS3** (inside tmux so it keeps running):
```bash
source /data/adeshm2/env.sh
cd /data/adeshm2/thesis-peft-rl
bash scripts/run_chat.sh
```
Wait for `Mini Carebot ready`, then copy the `http://localhost:7860/?token=...` line.

**On your Mac**, in a second Terminal window (keep it open; it shows no output):
```bash
ssh -N -L 7860:localhost:7860 adeshm2@dais3.uwb.edu
```
Open the copied `http://localhost:7860/?token=...` link in your browser.

Chat with a fine-tuned model later: `bash scripts/run_chat.sh --adapter outputs/<run>/adapter`.
Stop: Ctrl + C in the DAIS3 window. The chat uses GPU 1, so GPU 0 stays free for experiments.
