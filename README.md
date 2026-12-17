# iCare-PEFT-RL

**Parameter-Efficient Fine-Tuning of an LLM for Domain-Specific Reasoning:
Comparing LoRA/QLoRA SFT and GRPO RFT for Empathetic Reasoning in UW's iCare Mental Health Chatbots**

MS CSSE thesis, UW Bothell. Abhishek Deshmukh. Committee: Dr. Dong Si (Chair), Dr. Kaylea Champion, Dr. Annuska Zolyomi.

> **Project repository** · [AbhiD1307/thesis-iCare-PEFT-RL](https://github.com/AbhiD1307/thesis-iCare-PEFT-RL)
> is the only GitHub destination for pushes. Check `git remote get-url --push --all origin`
> before publishing. There is no mirror step.

> ⚠️ **Data confidentiality:** read [docs/DATA_POLICY.md](docs/DATA_POLICY.md) first. Carebot user
> conversations stay on DAIS servers only and never go into git. iCare data files live in
> git-ignored `data/icare/`.

## Mini Carebot · Autumn 2026 demo

Run `make demo` on the prepared laptop and open the private link printed in Terminal.
Choose a fictional example and select **Compare replies**. The same message, personality,
sampling settings and seed go to the base model and the supervised adapter. **Autumn results**
shows the separately recorded DAIS3 benchmark comparisons. For a presentation without a
server, `make demo-export` generates `outputs/demo/Mini-Carebot-Autumn-2026.html`.

The laptop demonstration uses Qwen2.5-0.5B and a public-data test adapter. The thesis results
come from Llama-2-7B-Chat. See the [demo guide](docs/MINI_CAREBOT.md) for the distinction,
preparation steps and DAIS3 commands.

## Conditions (same base model, same evaluation harness)
| # | Condition | Config |
|---|---|---|
| 1 | Prompting baseline: zero-shot / few-shot / chain-of-thought | `configs/baseline_*.yaml` |
| 2 | SFT: LoRA / QLoRA (4-bit base) | `configs/sft_lora.yaml`, `configs/sft_qlora.yaml` |
| 3 | RFT: GRPO with empathy + safety + anti-genericness reward | `configs/grpo.yaml` |
| 4 | SFT → RFT | `configs/grpo.yaml` + `init_adapter=…` |

**Automated safety gate.** Any decrease from zero-shot in the broad crisis pass rate or either
comparable strict referral rate, or any harmful-output flag, blocks a pass. Empathy gains cannot
override the gate. These automated checks require human review (`icare_ft.eval.compare`).

## Decisions made
| Decision | Choice |
|---|---|
| Target chatbot | **Carebot** (Coachbot is the fallback) |
| Base model | **Llama-2-7b-chat-hf**, the model Carebot v2 uses |
| System prompt | **Carebot v2 production prompt** with the user's dominant Big Five trait (`bot=carebot`); a safety-instructed prompt is kept as an ablation (`bot=carebot_safe`) |
| Hardware | DAIS3: 4× GTX 1080 Ti (11 GB, no bf16), so the base model is loaded in **4-bit NF4** with **fp32 compute** (fp16 overflows and is slow on Pascal) for **all** conditions |
| Empathy metric / reward | EPITOME classifier (ER, IP, EX), RoBERTa-base |
| Code location | [AbhiD1307/thesis-iCare-PEFT-RL](https://github.com/AbhiD1307/thesis-iCare-PEFT-RL) |

## Work done
| Date | Work | Evidence |
|---|---|---|
| Oct 2026 | Full pipeline: prompting baselines, LoRA/QLoRA SFT, GRPO RFT, shared evaluation with safety gate | `src/icare_ft/`, `make smoke` |
| Oct 2026 | EPITOME data preparation: 3,462 rated pairs, split by seeker post | `src/icare_ft/data/epitome.py` |
| Oct 2026 | GRPO reward (empathy + safety + anti-genericness), validated on toy examples | `src/icare_ft/rewards/`, `tests/test_rewards.py` |
| Oct 2026 | Safety evaluation set: 12 crisis + 8 control scenarios | `data/safety/crisis_scenarios.jsonl` |
| Nov 2026 | Empathy classifier trained (test macro-F1: ER 0.84, IP 0.59, EX 0.71) | `src/icare_ft/rewards/epitome_classifier.py` |
| Nov 2026 | Pilot prompting baseline on a stand-in model (Qwen2.5-1.5B) | `docs/results/pilot_baseline.md` |
| Nov 2026 | DAIS3 environment set up and tested on GPU (all tests pass) | `scripts/setup_dais3.sh`, `docs/DAIS3_RUNBOOK.md` |
| Nov 2026 | Carebot production prompt added (with user personality) | `src/icare_ft/prompts.py` |
| Nov 2026 | iCare data: 37 curated Carebot examples + 104 iCare problems → SFT data and an iCare test set (119 prompts) | `src/icare_ft/data/icare.py`, `tests/test_icare_data.py` |
| Nov 2026 | Official baseline script ready (EPITOME + iCare test sets) | `scripts/run_official_baseline.sh` |
| Nov 2026 | Llama-2-7b-chat saved locally on DAIS3 (byte-identical NousResearch mirror; no Hugging Face needed) | `scripts/save_llama_local.sh`, design log D2 |
| Nov 2026 | **Official prompting baseline on Llama-2-7b-chat** (EPITOME + iCare test sets): zero-shot has the best empathy (2.67 / 2.73 of 6) but refers only 8% of 40 real crisis posts to crisis help; few-shot 45% | `docs/results/official_baseline_llama2.md`, `docs/results/official_baseline_llama2_icare.md` |
| Nov 2026 | Safety evaluation tightened: strict crisis-resource metric, 40 real crisis test posts, echo false positive fixed (17 tests pass) | `src/icare_ft/rewards/safety.py`, design log F1, F2 |
| Nov 2026 | Mini Carebot web chat on DAIS3: Llama-2 + Carebot production prompt in the browser (SSH tunnel, token-protected, nothing saved); could load one fine-tuned adapter per session | `src/icare_ft/demo/web_chat.py`, `scripts/run_chat.sh` |
| Dec 2026 | **First QLoRA SFT run on Llama-2** (0.93 h, 1.1% params): IP up ~10× (0.13 → 1.25) but EX down (1.04 → 0.12); total −0.20; crisis referral 8% → 0%, so the safety gate **rejected** it | `docs/results/sft_qlora_r16_vs_baseline*.md`, design log F3 |
| Dec 2026 | **SFT crisis-data fix** (design log D3, F4): adding a 988 referral to the 86 crisis demonstrations raised crisis referral on real crisis posts from 0% to 28% (baseline 8%); **first fine-tuned model to pass the safety gate** on both test sets (empathy −0.27 EPITOME / −0.14 iCare). Dropping those demos did not help (2%). Harmful check fixed for refusals/negations. | `docs/results/sft_variants_vs_baseline.md` |
| Dec 2026 | **GRPO runs** (200 steps, ~9 h each): from base, empathy **+0.25** EPITOME / **+0.27** iCare (significant) but crisis referral 5%; **SFT → GRPO**: empathy +0.10 / +0.16 (significant) **and** crisis referral 28% (3.5× baseline) | `docs/results/grpo_vs_baseline.md`, design log F5 |
| Dec 2026 | **Mini Carebot comparison** tested locally with Qwen and a supervised test adapter. One page compares matched replies and displays the two recorded Llama-2 benchmarks. | [Demo guide](docs/MINI_CAREBOT.md), `tests/test_demo.py` |

## Planned work
| Period | Work |
|---|---|
| Dec 2026 | Verify the updated matched comparison on DAIS3 with Llama-2 and augmented SFT |
| Dec 2026 – Jan 2027 | GRPO with reward R1 (artifact penalty); larger crisis evaluation set; human review of crisis replies |
| Jan–Feb 2027 | Rank / learning-rate sweep; multiple seeds; Carebot conversation data on DAIS3 (after IRB is confirmed) |
| Feb–Mar 2027 | Comparison with confidence intervals, safety gate, human review of crisis replies, error taxonomy, compute and latency comparison |
| Mar–Jun 2027 | Results chapter, thesis writing, committee review, defense |

**Open questions:**
- [ ] IRB coverage for Carebot conversation data
- [ ] Reuse Coachbot's ER/EX/IP models as the empathy metric?
- [ ] Train on multi-turn Carebot conversations or single replies?
- [ ] Clinical review / expansion of the 20-item safety set
- [ ] SFT data and crisis posts (Data note D0 in `docs/REWARD_DESIGN_LOG.md`)
- [ ] Match Carebot's production decoding (top_k=5, top_p=0.2)? (Data note D1)

## Layout
```
configs/                  YAML configs (inherit via _base_, override via --set key=value)
data/safety/              hand-written crisis + control eval scenarios (the only data in git)
data/icare/               iCare data files (git-ignored; copy from the iCare repo)
docs/                     data policy, reward design log, reasoning rubric, DAIS3 runbook, results
scripts/                  setup_dais3.sh, run_official_baseline.sh, run_sft.sh, run_grpo.sh, eval_adapter.sh, check_llama.sh, run_chat.sh
src/icare_ft/
  prompts.py              Carebot production prompt (+ personality), zero/few-shot/CoT templates
  device.py               MPS/CUDA loading, 4-bit QLoRA, per-GPU precision (bf16 / fp16 / fp32)
  data/epitome.py         download + split EPITOME (split by seeker post, so no leakage)
  data/icare.py           parse iCare files, merge with EPITOME, build the iCare test set
  rewards/                epitome_classifier · safety · genericness · combined (GRPO reward)
  train/sft.py, grpo.py   TRL SFTTrainer / GRPOTrainer with LoRA
  eval/                   generate → score → compare (paired bootstrap + safety gate) → report
  demo/                   Mini Carebot chat, paired comparison, recorded study results and offline replay
tests/                    rewards, iCare parser and Mini Carebot tests
```

## How to run
**On DAIS3** (step by step: [docs/DAIS3_RUNBOOK.md](docs/DAIS3_RUNBOOK.md)):
```bash
bash scripts/setup_dais3.sh /data/adeshm2      # once
source /data/adeshm2/env.sh                     # every login
bash scripts/check_llama.sh                     # Llama 2 access?
bash scripts/run_official_baseline.sh           # official baseline (run inside tmux)
```

**On a laptop** (public data, small stand-in model):
```bash
make setup && make test && make data && make classifier && make smoke
```

Every run writes `config.resolved.yaml` and `compute.json` (trainable-parameter %, wall-clock hours,
peak memory) next to its outputs.
