"""YAML config loading with `_base_` inheritance and dotted CLI overrides."""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a config; `overrides` look like ["model.name_or_path=foo", "train.max_steps=20"]."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if base := cfg.pop("_base_", None):
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg


def run_dir(cfg: dict) -> Path:
    d = Path(cfg.get("output_root", "outputs")) / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_config(cfg: dict, out_dir: Path) -> None:
    (out_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_common_args(parser) -> None:
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. --set train.max_steps=20 seed=1")
