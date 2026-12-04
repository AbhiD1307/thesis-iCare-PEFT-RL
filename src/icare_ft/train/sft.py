"""SFT arm: LoRA / QLoRA supervised fine-tuning on empathy-annotated demonstrations.

Local smoke test:  python -m icare_ft.train.sft --config configs/sft_lora.yaml --set train.max_steps=10
DAIS (QLoRA):      python -m icare_ft.train.sft --config configs/sft_qlora.yaml --set model.name_or_path=<7B model>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from icare_ft.config import add_common_args, load_config, run_dir, save_config, set_seed
from icare_ft.device import (best_device, load_model_and_tokenizer, mixed_precision_flags, peak_memory_gb,
                             trainable_param_stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    out = run_dir(cfg)
    save_config(cfg, out)
    t, lc = cfg["train"], cfg["lora"]

    model, tok = load_model_and_tokenizer(cfg["model"])
    data_dir = Path(cfg["data"]["processed_dir"])
    ds = load_dataset("json", data_files={"train": str(data_dir / "sft_train.jsonl"),
                                          "val": str(data_dir / "sft_val.jsonl")})
    ds = ds.select_columns(["messages"])  # iCare rows also carry a `source` column

    peft_cfg = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                          target_modules=lc["target_modules"], task_type="CAUSAL_LM")
    sft_args = SFTConfig(
        output_dir=str(out / "trainer"),
        num_train_epochs=t["epochs"],
        max_steps=t["max_steps"],
        learning_rate=t["lr"],
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        warmup_steps=t["warmup"],
        max_length=t["max_length"],
        assistant_only_loss=False,   # see note below
        logging_steps=t["logging_steps"],
        eval_strategy="epoch" if t["max_steps"] < 0 else "no",
        save_strategy="epoch" if t["max_steps"] < 0 else "no",
        save_total_limit=1,
        **mixed_precision_flags(),
        gradient_checkpointing=best_device() == "cuda",
        report_to=cfg["tracking"]["report_to"],
        run_name=cfg["run_name"],
        seed=cfg["seed"],
    )
    # NOTE: loss is currently on the full conversation. Switching to assistant-only loss needs a
    # chat template with {% generation %} markers; decide before the full sweep and log it.
    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=ds["train"], eval_dataset=ds["val"],
                         processing_class=tok, peft_config=peft_cfg)

    params = trainable_param_stats(trainer.model)
    start = time.time()
    trainer.train()
    wall = time.time() - start
    trainer.model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")

    stats = {**params, "wall_clock_hours": wall / 3600, "device": best_device(),
             "peak_memory_gb": peak_memory_gb(), "train_examples": len(ds["train"])}
    (out / "compute.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
