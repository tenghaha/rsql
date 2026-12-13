"""Model/tokenizer loading, LoRA, and the reference-policy switch.

Hardware reality on this host: an RTX 4070 Laptop with 8 GB, of which ~2.9 GB is already
used by the desktop, leaving ~5 GB. A 3B model in bf16 is 6.2 GB, so the default is 4-bit
NF4 (≈2.8 GB including the fp16 embeddings) plus LoRA adapters. The reference policy is the
*same* weights with the adapter disabled, which costs nothing extra -- exactly the trick
used for memory-lean GRPO.
"""

from __future__ import annotations

import contextlib
import inspect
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


def _from_pretrained(model_path: str, quantization_config=None, dtype=None, attn: str | None = None,
                     device_map=None):
    """``from_pretrained`` with a ``dtype`` / ``torch_dtype`` compatibility shim."""
    from transformers import AutoModelForCausalLM

    kwargs = {"trust_remote_code": False}
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    if attn:
        kwargs["attn_implementation"] = attn
    if device_map is not None:
        kwargs["device_map"] = device_map
    signature = inspect.signature(AutoModelForCausalLM.from_pretrained)
    accepts_dtype = "dtype" in signature.parameters
    if dtype is not None:
        kwargs["dtype" if accepts_dtype else "torch_dtype"] = dtype
    try:
        return AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    except TypeError as exc:
        if dtype is not None and "dtype" in str(exc) and accepts_dtype:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = dtype
            return AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        raise


def load_model(cfg: dict, for_training: bool = False):
    """Load the base model, optionally 4-bit, on the local GPU."""
    model_cfg = cfg.get("model") or {}
    path = model_cfg.get("path")
    if not path or not os.path.isdir(path):
        raise FileNotFoundError(
            f"model path not found: {path!r}; run scripts/download_models.py --models 3b"
        )
    dtype = _torch_dtype(model_cfg.get("compute_dtype", "bfloat16"))
    attn = model_cfg.get("attn_implementation") or "sdpa"

    quantization_config = None
    if bool(model_cfg.get("load_in_4bit", True)):
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(model_cfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_double_quant", True)),
            bnb_4bit_compute_dtype=dtype,
        )

    device_map = {"": 0} if torch.cuda.is_available() else None
    model = _from_pretrained(path, quantization_config=quantization_config, dtype=dtype,
                             attn=attn, device_map=device_map)
    model.config.use_cache = not for_training
    if for_training:
        prepare_for_training(model)
    return model


def prepare_for_training(model, gradient_checkpointing: bool = True) -> None:
    from peft import prepare_model_for_kbit_training

    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        # keeps layernorms in fp32 and enables input grads for frozen embeddings
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)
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
