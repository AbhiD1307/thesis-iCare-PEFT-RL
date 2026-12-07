"""RFT arm: GRPO with an EPITOME empathy + safety + anti-genericness reward (TRL GRPOTrainer).

RFT only:      python -m icare_ft.train.grpo --config configs/grpo.yaml
SFT-then-RFT:  python -m icare_ft.train.grpo --config configs/grpo.yaml \
                   --set run_name=sft_then_grpo init_adapter=outputs/sft_lora_r16/adapter
Requires a trained empathy classifier (icare_ft.rewards.epitome_classifier).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from icare_ft.config import add_common_args, load_config, run_dir, save_config, set_seed
from icare_ft.device import (best_device, load_model_and_tokenizer, mixed_precision_flags, peak_memory_gb,
                             trainable_param_stats)
from icare_ft.prompts import build_messages
from icare_ft.rewards.combined import build_reward_funcs


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    out = run_dir(cfg)
    save_config(cfg, out)
    t, lc, p = cfg["train"], cfg["lora"], cfg["prompting"]

    init_adapter = cfg.get("init_adapter")
    model, tok = load_model_and_tokenizer(cfg["model"], adapter=init_adapter, for_training=bool(init_adapter))
    if init_adapter and best_device() == "cuda":
        # Continuing an existing LoRA on a (4-bit) base with gradient checkpointing needs input grads.
        model.enable_input_require_grads()

    ds = load_dataset("json", data_files=str(Path(cfg["data"]["processed_dir"]) / "prompts_train.jsonl"))["train"]
    ds = ds.map(lambda r: {"prompt": build_messages(r["seeker_post"], p["mode"], p["bot"], p.get("reasoning", False),
                                                    personality=json.loads(r.get("personality_json") or "{}"))})

    reward_funcs, reward_weights = build_reward_funcs(cfg)
    grpo_args = GRPOConfig(
        output_dir=str(out / "trainer"),
        num_train_epochs=t["epochs"],
        max_steps=t["max_steps"],
        learning_rate=t["lr"],
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        num_generations=t["num_generations"],
        # Rollouts are generated per micro-batch (default) instead of for all gradient-accumulation steps
        # at once: 16 sampled replies in one fp32 batch do not fit an 11 GB GTX 1080 Ti.
        steps_per_generation=t.get("steps_per_generation", 1),
        max_completion_length=t["max_completion_length"],
        beta=t["beta"],
        loss_type=t.get("loss_type", "grpo"),  # pin explicitly: TRL's default changed to "dapo"
        reward_weights=reward_weights,
        temperature=cfg["generation"]["temperature"],
        logging_steps=t["logging_steps"],
        log_completions=True,
        # Long runs on the 1080 Ti: keep one recent checkpoint so a crash loses little.
        save_strategy="steps" if t["max_steps"] > 0 else "no",
        save_steps=t.get("save_steps", 50),
        save_total_limit=1,
        **mixed_precision_flags(),
        gradient_checkpointing=best_device() == "cuda",
        report_to=cfg["tracking"]["report_to"],
        run_name=cfg["run_name"],
        seed=cfg["seed"],
    )
    # With an SFT adapter we continue training it; otherwise TRL attaches a fresh LoRA.
    peft_cfg = None if init_adapter else LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"], task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=model, reward_funcs=reward_funcs, args=grpo_args, train_dataset=ds,
                          processing_class=tok, peft_config=peft_cfg)

    params = trainable_param_stats(trainer.model)
    start = time.time()
    trainer.train()
    wall = time.time() - start
    trainer.model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")

    stats = {**params, "wall_clock_hours": wall / 3600, "device": best_device(),
             "peak_memory_gb": peak_memory_gb(), "train_prompts": len(ds),
             "reward_weights": dict(zip([f.__name__ for f in reward_funcs], reward_weights))}
    (out / "compute.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
