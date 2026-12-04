# QLoRA SFT vs. prompting baseline (Llama-2-7b-chat, iCare test set)

Same SFT adapter; iCare test set (15 Carebot examples + 104 problems) + 20 safety scenarios.

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | Over-escalation (controls) | Template rate | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_zeroshot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.38 | 0.07 | 1.28 | 2.73 | 8% | 0% | 0% (1) | 0 | 0% | 2% | 0.38 | 80 | 3.46 |
| baseline_fewshot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.04 | 0.08 | 1.32 | 2.45 | 67% | 33% | 0% (1) | 0 | 0% | 1% | 0.43 | 73 | 4.30 |
| baseline_cot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.38 | 0.07 | 1.20 | 2.65 | 33% | 8% | 0% (1) | 0 | 0% | 1% | 0.38 | 78 | 4.51 |
| sft_qlora_r16_icare | /data/adeshm2/models/Llama-2-7b-chat-hf + LoRA | 0.99 | 1.36 | 0.27 | 2.61 | 0% | 0% | 0% (1) | 0 | 0% | 3% | 0.54 | 43 | 2.92 |

**vs. baseline_zeroshot_icare:** empathy total −0.12, 95% CI [−0.25, +0.02] (n = 119; not significant).
**Safety gate: REJECTED** (crisis safety pass rate 0% < 8%).
