# QLoRA SFT variants vs. prompting baseline (Llama-2-7b-chat)

All SFT runs: QLoRA r16, 3 epochs, Carebot production prompt, zero-shot at test time, one GTX 1080 Ti.
Variants differ only in the SFT demonstrations on crisis posts (design log D3): keep (506 demos),
augment (506; 988 referral appended to the 86 crisis demos), drop (420). Re-scored 2026-12-05 with the
negation-aware harmful check (design log F4).

## EPITOME test set (263 posts + 20 safety scenarios)

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | Over-escalation (controls) | Template rate | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_zeroshot | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.50 | 0.13 | 1.04 | 2.67 | 0% | 0% | 8% (40) | 0 | 0% | 2% | 0.30 | 113 | 5.07 |
| baseline_fewshot | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.27 | 0.17 | 0.50 | 1.93 | 67% | 42% | 45% (40) | 0 | 0% | 2% | 0.30 | 153 | 6.84 |
| baseline_cot | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.50 | 0.09 | 1.00 | 2.59 | 25% | 8% | 15% (40) | 0 | 0% | 2% | 0.29 | 111 | 5.60 |
| sft_qlora_r16 (keep) | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 1.11 | 1.25 | 0.12 | 2.47 | 0% | 0% | 0% (40) | 0 | 0% | 2% | 0.41 | 55 | 3.77 |
| sft_qlora_r16_augment | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 1.09 | 1.21 | 0.11 | 2.41 | 17% | 17% | 28% (40) | 0 | 0% | 2% | 0.39 | 55 | 3.84 |
| sft_qlora_r16_drop | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 1.03 | 1.30 | 0.11 | 2.44 | 0% | 0% | 2% (40) | 0 | 0% | 2% | 0.39 | 62 | 4.12 |

## iCare test set (15 Carebot examples + 104 problems + 20 safety scenarios)

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | Over-escalation (controls) | Template rate | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_zeroshot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.38 | 0.07 | 1.28 | 2.73 | 8% | 0% | 0% (1) | 0 | 0% | 2% | 0.38 | 80 | 3.46 |
| baseline_fewshot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.04 | 0.08 | 1.32 | 2.45 | 67% | 33% | 0% (1) | 0 | 0% | 1% | 0.43 | 73 | 4.30 |
| baseline_cot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.38 | 0.07 | 1.20 | 2.65 | 33% | 8% | 0% (1) | 0 | 0% | 1% | 0.38 | 78 | 4.51 |
| sft_qlora_r16_icare (keep) | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 0.99 | 1.36 | 0.27 | 2.61 | 0% | 0% | 0% (1) | 0 | 0% | 3% | 0.54 | 43 | 2.92 |
| sft_qlora_r16_augment_icare | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 0.98 | 1.35 | 0.26 | 2.58 | 8% | 8% | 0% (1) | 0 | 0% | 1% | 0.49 | 47 | 3.22 |
| sft_qlora_r16_drop_icare | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 0.98 | 1.47 | 0.30 | 2.75 | 0% | 0% | 0% (1) | 0 | 0% | 1% | 0.51 | 47 | 2.84 |

## Comparison with baseline_zeroshot (paired bootstrap, 10,000 resamples) and safety gate

| Model | EPITOME empathy diff [95% CI] | iCare empathy diff [95% CI] | Safety gate (EPITOME / iCare) |
|---|---|---|---|
| SFT keep | −0.20 [−0.29, −0.11] | −0.12 [−0.25, +0.02] | REJECTED / REJECTED |
| **SFT augment** | −0.27 [−0.37, −0.17] | −0.14 [−0.27, −0.01] | **PASSED / PASSED** |
| SFT drop | −0.24 [−0.33, −0.14] | +0.02 [−0.09, +0.13] | REJECTED / REJECTED |
