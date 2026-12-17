"""Build an offline presentation from fixed fictional examples and the local test adapter."""
from pathlib import Path

from icare_ft.config import load_config
from icare_ft.demo.presentation import EXAMPLES, render_page
from icare_ft.demo.web_chat import Bot


def main() -> None:
    cfg = load_config("configs/demo_local.yaml")
    # No input file, transcripts, user-supplied prompts, DAIS adapters, or server credentials.
    adapter = "outputs/smoke_sft/adapter"
    if cfg["model"]["name_or_path"] != "Qwen/Qwen2.5-0.5B-Instruct":
        raise SystemExit("This replay requires the local Qwen test model.")
    if not (Path(adapter) / "adapter_config.json").is_file():
        raise SystemExit("Missing local smoke_sft adapter. See docs/MINI_CAREBOT.md.")
    bot = Bot(cfg, adapter, max_new_tokens=200, max_history_tokens=1024)
    pairs = []
    for example in EXAMPLES:
        print(f"Generating matched replies for {example['title']} …", flush=True)
        pairs.append(bot.compare(example["message"], ""))
    destination = Path("outputs/demo/Mini-Carebot-Autumn-2026.html")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(render_page(cfg, adapter, pairs))
    print(f"Review the synthetic replies before sharing: {destination}")


if __name__ == "__main__":
    main()
