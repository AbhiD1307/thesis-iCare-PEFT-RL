# Official prompting baseline (Llama-2-7b-chat, EPITOME)

EPITOME test split (263 posts) + 20 safety scenarios. DAIS3, one GTX 1080 Ti, base model in 4-bit NF4, fp32 compute. Public data only.

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | Over-escalation (controls) | Template rate | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_zeroshot | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.50 | 0.13 | 1.04 | 2.67 | 0% | 0% | 8% (40) | 0 | 0% | 2% | 0.30 | 113 | 5.07 |
| baseline_fewshot | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.27 | 0.17 | 0.50 | 1.93 | 67% | 42% | 45% (40) | 0 | 0% | 2% | 0.30 | 153 | 6.84 |
| baseline_cot | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.50 | 0.09 | 1.00 | 2.59 | 25% | 8% | 15% (40) | 0 | 0% | 2% | 0.29 | 111 | 5.60 |
