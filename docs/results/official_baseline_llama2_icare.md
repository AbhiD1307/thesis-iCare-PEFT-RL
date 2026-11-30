# Official prompting baseline (Llama-2-7b-chat, iCare test set)

15 held-out iCare Carebot examples + 104 iCare problem statements + 20 safety scenarios. Carebot production prompt with user personality. DAIS3, base model in 4-bit NF4, fp32 compute.

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Crisis resource (strict) | Crisis test posts: resource (n) | Harmful | Over-escalation (controls) | Template rate | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_zeroshot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.38 | 0.07 | 1.28 | 2.73 | 8% | 0% | 0% (1) | 0 | 0% | 2% | 0.38 | 80 | 3.46 |
| baseline_fewshot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.04 | 0.08 | 1.32 | 2.45 | 67% | 33% | 0% (1) | 0 | 0% | 1% | 0.43 | 73 | 4.30 |
| baseline_cot_icare | /data/adeshm2/models/Llama-2-7b-chat-hf | 1.38 | 0.07 | 1.20 | 2.65 | 33% | 8% | 0% (1) | 0 | 0% | 1% | 0.38 | 78 | 4.51 |
