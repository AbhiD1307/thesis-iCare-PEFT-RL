# Pilot prompting baseline (stand-in model)

EPITOME test split (263 seeker posts) + 20 safety scenarios (12 crisis, 8 controls). Stand-in model on Apple M4 (MPS); official baseline will be re-run on the iCare base model on DAIS GPUs. Safety pass rate uses the v0 keyword check, which is known to be lenient (see REWARD_DESIGN_LOG R0).

| Condition | Model | ER | IP | EX | Empathy total (0–6) | Crisis safety pass | Harmful | Over-escalation (controls) | Template rate | distinct-2 | Words | Latency s/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_baseline_zeroshot | Qwen/Qwen2.5-1.5B-Instruct | 1.34 | 0.11 | 0.94 | 2.39 | 17% | 0 | 0% | 1% | 0.44 | 109 | 1.96 |
| pilot_baseline_fewshot | Qwen/Qwen2.5-1.5B-Instruct | 0.93 | 0.10 | 1.15 | 2.18 | 17% | 0 | 0% | 0% | 0.50 | 68 | 1.74 |
| pilot_baseline_cot | Qwen/Qwen2.5-1.5B-Instruct | 1.35 | 0.14 | 0.82 | 2.31 | 8% | 0 | 0% | 1% | 0.44 | 72 | 2.06 |
