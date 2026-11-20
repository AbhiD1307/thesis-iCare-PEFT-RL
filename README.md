# iCare-PEFT-RL

**Parameter-Efficient Fine-Tuning of an LLM for Domain-Specific Reasoning:
Comparing LoRA/QLoRA SFT and GRPO RFT for Empathetic Reasoning in UW's iCare Mental Health Chatbots**

MS CSSE thesis, UW Bothell. Abhishek Deshmukh. Committee: Dr. Dong Si (Chair), Dr. Kaylea Champion, Dr. Annuska Zolyomi.

> **Official location:** DAIS iCare repo, branch `abhishek/peft-rl`, folder `thesis-peft-rl/`
> (https://github.com/DrDongSi/icare/tree/abhishek/peft-rl/thesis-peft-rl). Develop here, `git push`,
> then run `bash scripts/sync_to_icare.sh` to copy the new commits there.

> ⚠️ **Data confidentiality:** read [docs/DATA_POLICY.md](docs/DATA_POLICY.md) first. iCare data never goes on a
> personal machine or into git. Local development uses the public EPITOME corpus only.

## Research questions
- **RQ1:** Does LoRA/QLoRA SFT improve EPITOME empathy over a prompting-only baseline?
- **RQ2:** Does GRPO RFT improve empathy beyond SFT, and at what extra compute cost?
- **RQ3:** What errors does each method make, and does either one weaken safety behavior?

## Conditions (same base model, same eval harness)
| # | Condition | Config |
|---|---|---|
| 1 | Prompting baseline: zero-shot / few-shot / CoT | `configs/baseline_*.yaml` |
| 2 | SFT: LoRA (local + DAIS) / QLoRA (DAIS, CUDA only) | `configs/sft_lora.yaml`, `configs/sft_qlora.yaml` |
| 3 | RFT: GRPO with EPITOME + safety + anti-genericness reward | `configs/grpo.yaml` |
| 4 | SFT → RFT | `configs/grpo.yaml` + `init_adapter=…` |

**Safety gate:** a fine-tuned model with a lower crisis-escalation pass rate than the baseline, or with any
harmful response, is rejected no matter how well it scores on empathy (`icare_ft.eval.compare`).

## Layout
```
configs/                  YAML configs (inherit via _base_, override via --set key=value)
data/safety/              hand-written crisis + control eval scenarios (the only data in git)
docs/                     data policy, reward design log, reasoning rubric
src/icare_ft/
  prompts.py              Carebot/Coachbot system prompts, zero/few-shot/CoT templates
  device.py               MPS/CUDA model loading, QLoRA, param + memory stats
  data/epitome.py         download + split EPITOME (split by seeker post, so no leakage)
  rewards/                epitome_classifier · safety · genericness · combined (GRPO reward funcs)
  train/sft.py, grpo.py   TRL SFTTrainer / GRPOTrainer with LoRA
  eval/                   generate → score → compare (paired bootstrap + safety gate)
tests/                    reward toy-example validation
```

## Quickstart (laptop, public data)
```bash
make setup        # venv + deps (on DAIS GPUs: pip install -e ".[cuda,dev]")
make test         # reward sanity tests
make data         # download + prepare EPITOME
make classifier   # train EPITOME empathy scorer (reward + metric)
make smoke        # tiny end-to-end SFT + GRPO + eval run
```

## Full pipeline (DAIS GPUs)
```bash
M=meta-llama/Llama-2-7b-chat-hf       # or the base model confirmed with the iCare team
make baseline MODEL=$M
make sft MODEL=$M                      # or configs/sft_qlora.yaml for QLoRA
make grpo MODEL=$M
make sft-grpo MODEL=$M
make eval-sft_lora_r16 CONFIG=configs/sft_lora.yaml MODEL=$M
make eval-grpo_epitome_safety CONFIG=configs/grpo.yaml MODEL=$M
make eval-sft_then_grpo CONFIG=configs/grpo.yaml MODEL=$M
make compare
```
Repeat over seeds with `--set seed=N run_name=…_sN`. Every run writes `config.resolved.yaml` and
`compute.json` (trainable-parameter %, wall-clock hours, peak memory).

## Open decisions (confirm with Dr. Si / iCare team)
- [ ] Carebot vs. Coachbot target (Carebot assumed)
- [ ] Base model (LLaMA-2 7B default vs. a newer open model)
- [ ] iCare production system prompt (replace the placeholder in `prompts.py`)
- [ ] IRB determination before any iCare data access
- [ ] Clinically reviewed safety scenario set (current `data/safety/` is a 20-item seed)
- [ ] SFT data and crisis posts (see Data note D0 in `docs/REWARD_DESIGN_LOG.md`)
