# Mini Carebot · Autumn 2026 demonstration

Mini Carebot lets a reviewer ask a concrete question about one fictional message. Does the
reply address the concern in the message, or does it make assumptions and move straight to
advice? The study’s automated scores answer a different question across held-out prompts.

## Choose a demonstration

| View | What it shows | What it needs |
| --- | --- | --- |
| Offline replay | Three fixed fictional prompts and six generated replies, with a question for each pair | Open `outputs/demo/Mini-Carebot-Autumn-2026.html` in a browser with JavaScript enabled. No login or network. |
| Laptop session | Matched single-turn comparison and multi-turn chat using Qwen2.5-0.5B-Instruct and the local SFT test adapter | Prepared local environment, cached Qwen weights and `outputs/smoke_sft/adapter` |
| DAIS3 session | Llama-2-7B-Chat compared with a selected thesis adapter | Updated code on DAIS3, authenticated SSH tunnel, available GPU and matching checkpoint |
| Autumn results | Recorded Llama-2 differences and automated safety gates for five training conditions | Included in both replay and live sessions. Switching tabs does not run evaluation. |

### Present in about one minute

1. Select **Exam stress**. The student has already taken the exam and worries about disappointing family.
2. In a live session, choose **Neutral** and **Compare replies**. The replay already displays both replies. The same Carebot v2 prompt goes to the model with the adapter off and on. Each generation starts from the same seed, with no earlier conversation.
3. Read one specific detail from each reply. In the recorded example, the base model recommends preparing for the test. The shorter adapted reply acknowledges the pressure. Neither directly explores the family concern. This observation motivates human review.
4. Open **Autumn results** and switch between **EPITOME** and **iCare**. The chart uses the [8 December Llama-2 comparison](results/grpo_vs_baseline.md). Both GRPO conditions improved automated empathy. Each fell below one safety gate. Augmented SFT met both gates and scored lower on empathy.
5. End with the Winter plan to inspect the crisis responses, expand the test set and replicate both GRPO conditions with an artifact penalty. A useful question for the committee is which cases should receive expert review first.

## Run on the prepared laptop

From the project root, run:

```bash
make test
make demo
```

Open the private URL from Terminal. Stop the server with Ctrl+C. For another port, run
`bash scripts/run_chat.sh --local --adapter outputs/smoke_sft/adapter --port 7861`.
For base-model chat alone, use `bash scripts/run_chat.sh --local`. Changing the chat
personality clears that conversation. The comparison always starts fresh. If a reply hits
the generation cap, the interface marks it so readers can tell it may be incomplete.

The demo uses the CPU, four threads and the local Hugging Face cache. It does not download
weights when launched. On a fresh checkout, run `make setup` and `make data` for public
EPITOME only. If the test adapter is absent, prepare it with the small SFT run below. Skip
this step when the adapter already exists.

```bash
PYTHONPATH=src .venv/bin/python -m icare_ft.train.sft --config configs/sft_lora.yaml \
  --set run_name=smoke_sft train.max_steps=5 train.batch_size=2 train.grad_accum=1 train.max_length=512
```

To regenerate the offline file, run `make demo-export`. This replaces the local HTML replay
with six new generations from the three hard-coded examples. No chat history is read.
Review all six replies before sharing. Latencies vary by machine and are single observations.
A fixed seed does not guarantee identical text across hardware or software versions.

## Run the thesis model on DAIS3

Follow the [SSH and GPU instructions](DAIS3_RUNBOOK.md#mini-carebot-web-chat-and-matched-comparison)
once the updated demo is available there. Start with `outputs/sft_qlora_r16_augment/adapter`.
For the two reinforcement conditions, restart with `outputs/grpo_r16/adapter` or
`outputs/sft_grpo_r16/adapter`. Verify the displayed adapter and base model before presenting.
Each comparison temporarily disables the selected adapter for the first generation and then
restores it. This uses one copy of the base model. An authenticated DAIS3 run is still needed
to verify the updated comparison with those checkpoints.

## Interpret the results

- Points show paired changes in the automated empathy score on a 0–6 scale, relative to zero-shot. The lines are paired bootstrap 95% intervals over held-out prompts. They do not measure training-seed variation.
- The 40 flagged EPITOME posts and 12 separate crisis scenarios have different denominators. Only one of the 119 iCare benchmark prompts was crisis-flagged. The study reports the scenario check separately.
- A drop in a comparable crisis measure or any harmful-output flag blocks the automated gate. These checks cannot establish clinical safety. A local response pair cannot substantiate a thesis performance claim.

Use fictional messages only. The live server listens on loopback, requires a temporary token
and writes no transcript files. Never share the private address, user conversations, DAIS
checkpoints or iCare generations. Keep generated files under the ignored `outputs/` directory.
See the [data policy](DATA_POLICY.md).
