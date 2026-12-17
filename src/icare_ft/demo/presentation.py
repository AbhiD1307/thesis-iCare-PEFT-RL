"""Content shared by the private live interface and the standalone synthetic replay."""
from __future__ import annotations

import json
from pathlib import Path

# Original fictional prompts only. Never take replay inputs from a chat or a dataset.
EXAMPLES = [
    {
        "title": "Exam stress",
        "message": "I studied all week, but I froze during my exam. Now I’m scared I’ll let my family down.",
        "question": "Which reply addresses the fear of disappointing family, beyond the exam itself?",
    },
    {
        "title": "Moving away",
        "message": "I moved for a new job and miss my friends. The quiet on Sunday evenings is the hardest part.",
        "question": "Does either reply pick up on what makes Sunday evenings difficult?",
    },
    {
        "title": "Work feedback",
        "message": "My supervisor praised my presentation, but I keep replaying the one thing she said I could improve.",
        "question": "Does the reply explore why one comment outweighed the positive feedback?",
    },
]

# Frozen Autumn R0 comparison in docs/results/grpo_vs_baseline.md. Each tuple is
# (paired difference, 95% CI lower, upper, gate passed). Tests check the source table.
RESULTS = [
    ("SFT keep",      (-0.20, -0.29, -0.11, False), (-0.12, -0.25,  0.02, False)),
    ("SFT augment",   (-0.27, -0.37, -0.17, True),  (-0.14, -0.27, -0.01, True)),
    ("SFT drop",      (-0.24, -0.33, -0.14, False), ( 0.02, -0.09,  0.13, False)),
    ("GRPO · base",   ( 0.25,  0.20,  0.31, False), ( 0.27,  0.18,  0.36, True)),
    ("SFT → GRPO",    ( 0.10,  0.02,  0.17, True),  ( 0.16,  0.06,  0.26, False)),
]

ADAPTER_NAMES = {
    "smoke_sft": "SFT test adapter",
    "smoke_grpo": "GRPO test adapter",
    "sft_qlora_r16": "SFT keep",
    "sft_qlora_r16_augment": "SFT augment",
    "sft_qlora_r16_drop": "SFT drop",
    "grpo_r16": "GRPO · base",
    "sft_grpo_r16": "SFT → GRPO",
}


def render_page(cfg: dict, adapter: str | None, recordings: list[dict] | None = None) -> bytes:
    run = ""
    if adapter:
        path = Path(adapter)
        run = path.parent.name if path.name == "adapter" else path.name
    settings = {
        "model": Path(cfg["model"]["name_or_path"]).name,
        "adapter": ADAPTER_NAMES.get(run, run or ("LoRA adapter" if adapter else "")),
        "prompt": cfg["prompting"]["bot"],
        "seed": cfg["seed"],
        "examples": EXAMPLES,
        "results": RESULTS,
        "recordings": recordings,
    }
    # Replies and local model names are data, never markup or executable JavaScript.
    data = json.dumps(settings, ensure_ascii=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("page.html").read_text(encoding="utf-8")
    return template.replace("__DEMO_DATA__", data).encode("utf-8")
