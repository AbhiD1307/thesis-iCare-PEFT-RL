PY := PYTHONPATH=src .venv/bin/python
MODEL ?=                      # e.g. make baseline MODEL=meta-llama/Llama-2-7b-chat-hf
SET := $(if $(strip $(MODEL)),model.name_or_path=$(strip $(MODEL)),)

.PHONY: setup test data classifier baseline sft grpo sft-grpo eval-sft eval-grpo compare smoke demo demo-export

setup:
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

# These laptop targets use cached Qwen weights and the public-data smoke adapter.
demo:
	bash scripts/run_chat.sh --local --adapter outputs/smoke_sft/adapter

demo-export:
	HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 $(PY) -m icare_ft.demo.replay

data:
	$(PY) -m icare_ft.data.epitome --config configs/base.yaml

classifier:
	$(PY) -m icare_ft.rewards.epitome_classifier --config configs/epitome_classifier.yaml

# --- Condition 1: prompting baselines -------------------------------------------------
baseline:
	for c in zeroshot fewshot cot; do \
	  $(PY) -m icare_ft.eval.generate --config configs/baseline_$$c.yaml --set $(SET) && \
	  $(PY) -m icare_ft.eval.score --config configs/baseline_$$c.yaml --gens outputs/baseline_$$c/generations.jsonl; \
	done

# --- Conditions 2-4: SFT, RFT, SFT-then-RFT --------------------------------------------
sft:
	$(PY) -m icare_ft.train.sft --config configs/sft_lora.yaml --set $(SET)

grpo:
	$(PY) -m icare_ft.train.grpo --config configs/grpo.yaml --set $(SET)

sft-grpo:
	$(PY) -m icare_ft.train.grpo --config configs/grpo.yaml --set $(SET) run_name=sft_then_grpo init_adapter=outputs/sft_lora_r16/adapter

eval-%:  # make eval-sft_lora_r16 CONFIG=configs/sft_lora.yaml
	$(PY) -m icare_ft.eval.generate --config $(CONFIG) --adapter outputs/$*/adapter --set run_name=$* $(SET)
	$(PY) -m icare_ft.eval.score --config $(CONFIG) --gens outputs/$*/generations.jsonl

compare:
	$(PY) -m icare_ft.eval.compare --baseline outputs/baseline_fewshot \
	  --conditions outputs/sft_lora_r16 outputs/grpo_epitome_safety outputs/sft_then_grpo

# Fast end-to-end plumbing check on a laptop (tiny model, few steps).
smoke:
	$(PY) -m icare_ft.train.sft --config configs/sft_lora.yaml --set run_name=smoke_sft train.max_steps=5 train.batch_size=2 train.grad_accum=1 train.max_length=512
	$(PY) -m icare_ft.train.grpo --config configs/grpo.yaml --set run_name=smoke_grpo train.max_steps=2 train.batch_size=2 train.grad_accum=2 train.num_generations=4 train.max_completion_length=64
	$(PY) -m icare_ft.eval.generate --config configs/sft_lora.yaml --adapter outputs/smoke_sft/adapter --limit 8 --set run_name=smoke_eval_sft
	$(PY) -m icare_ft.eval.score --config configs/base.yaml --gens outputs/smoke_eval_sft/generations.jsonl
