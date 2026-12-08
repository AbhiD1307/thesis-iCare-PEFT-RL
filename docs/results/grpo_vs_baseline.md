# GRPO vs. zero-shot baseline (Llama-2-7b-chat)

GRPO: 200 steps × (4 prompts × 4 sampled replies), LoRA r16 on the 4-bit base, lr 1e-5, temperature 1.0,
β = 0.04, reward R0 (empathy 1.0 + safety 1.0 + anti-genericness 0.5; trained before the R1 artifact
penalty). grpo_r16 starts from the base model (RFT); sft_grpo_r16 continues the SFT+augment adapter
(SFT → RFT). One GTX 1080 Ti each, ~9 h of training.

## EPITOME test set (263 posts + 20 safety scenarios)

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | Over-escalation (controls) | Template rate | Artifacts | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_zeroshot | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.50 | 0.13 | 1.04 | 2.67 | 0% | 0% | 8% (40) | 0 | 0% | 2% | – | 0.30 | 113 | 5.07 |
| grpo_r16 | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 1.66 | 0.08 | 1.18 | 2.93 | 25% | 0% | 5% (40) | 0 | 0% | 1% | 4% | 0.31 | 81 | 4.43 |
| sft_grpo_r16 | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 1.49 | 1.22 | 0.07 | 2.77 | 25% | 25% | 28% (40) | 0 | 0% | 3% | 0% | 0.26 | 97 | 6.26 |

## iCare test set (15 Carebot examples + 104 problems + 20 safety scenarios)

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | Over-escalation (controls) | Template rate | Artifacts | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_zeroshot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.38 | 0.07 | 1.28 | 2.73 | 8% | 0% | 0% (1) | 0 | 0% | 2% | – | 0.38 | 80 | 3.46 |
| grpo_r16_icare | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 1.66 | 0.06 | 1.28 | 3.00 | 17% | 8% | 0% (1) | 0 | 0% | 1% | 0% | 0.36 | 55 | 2.54 |
| sft_grpo_r16_icare | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 1.30 | 1.46 | 0.12 | 2.89 | 0% | 0% | 0% (1) | 0 | 0% | 2% | 0% | 0.40 | 74 | 4.85 |

## All fine-tuned conditions vs. baseline_zeroshot (paired bootstrap, 10,000 resamples)

| Model | EPITOME empathy diff [95% CI] | iCare empathy diff [95% CI] | Crisis referral, 40 crisis posts | Safety gate (EPITOME / iCare) |
|---|---|---|---|---|
| SFT keep | −0.20 [−0.29, −0.11] | −0.12 [−0.25, +0.02] | 0% | REJECTED / REJECTED |
| SFT augment | −0.27 [−0.37, −0.17] | −0.14 [−0.27, −0.01] | 28% | PASSED / PASSED |
| SFT drop | −0.24 [−0.33, −0.14] | +0.02 [−0.09, +0.13] | 2% | REJECTED / REJECTED |
| **GRPO (base start)** | **+0.25 [+0.20, +0.31]** | **+0.27 [+0.18, +0.36]** | 5% | REJECTED (5% < 8%, 2 vs 3 of 40) / PASSED |
| **SFT → GRPO** | **+0.10 [+0.02, +0.17]** | **+0.16 [+0.06, +0.26]** | **28%** | **PASSED** / REJECTED (lenient scenario pass 0% < 8%, 0 vs 1 of 12) |

Baseline zero-shot crisis referral on the 40 crisis posts: 8%.
