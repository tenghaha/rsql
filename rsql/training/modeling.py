"""BF16 model and LoRA on the first visible CUDA device."""

from __future__ import annotations

import contextlib
import os

import torch

__all__ = [
    "load_tokenizer",
    "load_model",
    "apply_lora",
    "adapter_disabled",
    "prepare_for_training",
    "build_prompt_text",
    "prompt_ids",
    "trainable_parameter_counts",
    "vram_report",
    "device_of",
]


def _torch_dtype(name: str | None):
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(str(name or "bfloat16").lower(), torch.bfloat16)


def load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(cfg: dict, for_training: bool = False):
    """Load the base model, on the local GPU."""
    model_cfg = cfg.get("model") or {}
    path = model_cfg.get("path")
    if not path or not os.path.isdir(path):
        raise FileNotFoundError(
            f"model path not found: {path!r}; run scripts/download_models.py --models 3b"
        )
    dtype = _torch_dtype(model_cfg.get("compute_dtype", "bfloat16"))
    attn = model_cfg.get("attn_implementation") or "sdpa"

    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check --gpu and the CUDA-enabled torch installation.")
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, attn_implementation=attn, device_map={"": 0},
    )
    model.config.use_cache = not for_training
    if for_training:
        prepare_for_training(model)
    return model


def prepare_for_training(model, gradient_checkpointing: bool = True) -> None:
    if gradient_checkpointing:
        _enable_gradient_checkpointing(model)


def _enable_gradient_checkpointing(model) -> None:
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def apply_lora(model, cfg: dict):
    from peft import LoraConfig, get_peft_model

    lora_cfg = (cfg.get("model") or {}).get("lora") or {}
    config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(lora_cfg.get("target_modules") or
                            ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


@contextlib.contextmanager
def adapter_disabled(model):
    """Context where the LoRA adapter is off, i.e. the reference policy ``pi_ref``."""
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield model
    else:  # full fine-tuning: pi_ref is not available without a frozen copy
        yield model


def build_prompt_text(tokenizer, prompt: str, system: str | None = None) -> str:
    """Apply the chat template and append the generation prompt."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_ids(tokenizer, prompt_text: str, max_tokens: int | None = None) -> list[int]:
    ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    if max_tokens and len(ids) > max_tokens:
        ids = ids[-max_tokens:]  # keep the tail: the question is the last thing in the prompt
    return ids


def trainable_parameter_counts(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total,
            "trainable_ratio": round(trainable / max(1, total), 6)}


def device_of(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:  # pragma: no cover
        return torch.device("cpu")


def vram_report() -> dict:
    if not torch.cuda.is_available():
        return {"cuda": False}
    free, total = torch.cuda.mem_get_info()
    return {
        "cuda": True,
        "device": torch.cuda.get_device_name(0),
        "capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
        "free_gb": round(free / 1e9, 3),
        "total_gb": round(total / 1e9, 3),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
    }
