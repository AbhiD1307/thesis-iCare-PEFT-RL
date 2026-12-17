"""Device / model loading helpers that work on both a Mac (MPS) and DAIS CUDA servers."""
from __future__ import annotations

import torch


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cuda_capability() -> int:
    return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


def cuda_has_bf16() -> bool:
    # Native bf16 needs Ampere (compute capability 8.x) or newer.
    return cuda_capability() >= 8


def cuda_has_fast_fp16() -> bool:
    # Volta/Turing (7.x) and newer. Consumer Pascal cards such as DAIS3's GTX 1080 Ti (6.1) run fp16
    # at ~1/64 of fp32 speed and Llama-2 overflows to inf/nan in fp16 there, so they use fp32.
    return cuda_capability() >= 7


def torch_dtype(name: str):
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
    if best_device() == "cpu" and dtype != torch.float32:
        return torch.float32
    if best_device() == "cuda" and dtype != torch.float32:
        if not cuda_has_fast_fp16():
            return torch.float32
        if dtype == torch.bfloat16 and not cuda_has_bf16():
            return torch.float16
    return dtype


def mixed_precision_flags() -> dict:
    """bf16/fp16 kwargs for TrainingArguments that match the GPU (both off = fp32)."""
    if best_device() != "cuda" or not cuda_has_fast_fp16():
        return {"bf16": False, "fp16": False}
    return {"bf16": cuda_has_bf16(), "fp16": not cuda_has_bf16()}


# Official chat template from meta-llama/Llama-2-7b-chat-hf (tokenizer_config.json). Some mirrors,
# e.g. NousResearch/Llama-2-7b-chat-hf, ship the same weights without it.
LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}"
    "{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}"
    "{% set system_message = false %}{% endif %}{% for message in loop_messages %}"
    "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}"
    "{% if loop.index0 == 0 and system_message != false %}"
    "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}"
    "{% else %}{% set content = message['content'] %}{% endif %}"
    "{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ ' '  + content.strip() + ' ' + eos_token }}{% endif %}{% endfor %}"
)


def load_model_and_tokenizer(model_cfg: dict, adapter: str | None = None, for_training: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"dtype": torch_dtype(model_cfg.get("dtype", "bfloat16"))}
    if model_cfg.get("load_in_4bit"):
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA (load_in_4bit) needs CUDA + bitsandbytes; run on DAIS GPUs "
                               "or use configs/sft_lora.yaml locally.")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=kwargs["dtype"])
        # One process = one GPU; pick which with CUDA_VISIBLE_DEVICES.
        kwargs["device_map"] = {"": torch.cuda.current_device()}

    tok = AutoTokenizer.from_pretrained(model_cfg["name_or_path"])
    if tok.chat_template is None and "llama-2" in model_cfg["name_or_path"].lower():
        tok.chat_template = LLAMA2_CHAT_TEMPLATE
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_cfg["name_or_path"], **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
    if "device_map" not in kwargs:
        model.to(model_cfg.get("device") or best_device())
    return model, tok


def trainable_param_stats(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total,
            "trainable_pct": 100 * trainable / total if total else 0.0}


def peak_memory_gb() -> float | None:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 1e9  # current, not peak — MPS has no peak counter
    return None
