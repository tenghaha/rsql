"""Token log-probabilities and the GRPO objective terms.

Why not just use ``model(...).logits``? For Qwen2.5-Coder-3B the vocabulary is 151,936 and a
1200-token sequence would materialise a 1200x151936 fp32 tensor (~0.73 GB) before
``log_softmax`` adds its own output -- impossible next to a 4-bit model on a 5 GB budget. So
the LM head is applied in sequence chunks under ``torch.utils.checkpoint``: memory stays
O(chunk), and only the per-token log-probability vector (a few kB) survives.

The GRPO terms follow DeepSeekMath / the paper's Eq. (1):

    ratio_t = exp(log pi_theta - log pi_old)
    L_surr  = -min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)
    KL      = exp(log_r) - log_r - 1,  log_r = log pi_theta - log pi_ref      (k3, >= 0)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["unwrap_for_logprobs", "completion_logprobs", "grpo_terms", "completion_mask_tensor"]


def unwrap_for_logprobs(model):
    """Return ``(transformer_backbone, lm_head)`` for a (possibly PEFT/quantised) model."""
    core = model
    if hasattr(core, "get_base_model"):
        core = core.get_base_model()
    inner = getattr(core, "model", None)
    head = getattr(core, "lm_head", None)
    if inner is None or head is None:
        raise TypeError(f"cannot find .model/.lm_head on {type(core).__name__}")
    return inner, head


def _logp_chunk(hidden_chunk, target_chunk, lm_head):
    logits = lm_head(hidden_chunk)
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, target_chunk.unsqueeze(-1)).squeeze(-1)


def completion_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    chunk: int = 256,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Per-token log-probabilities of the completion tokens.

    ``input_ids`` is ``[B, L]`` (prompt + completion); the returned tensor is ``[B, L-prompt_len]``.
    """
    if input_ids.shape[1] <= prompt_len:
        return input_ids.new_zeros((input_ids.shape[0], 0), dtype=torch.float32)
    inner, head = unwrap_for_logprobs(model)
    output = inner(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = output.last_hidden_state
    seq_len = input_ids.shape[1]
    # logp of token t comes from position t-1
    hidden_sel = hidden[:, prompt_len - 1:seq_len - 1, :]
    targets = input_ids[:, prompt_len:seq_len]

    pieces: list[torch.Tensor] = []
    use_ckpt = use_checkpoint and torch.is_grad_enabled() and hidden_sel.requires_grad
    for start in range(0, hidden_sel.shape[1], max(1, chunk)):
        hidden_chunk = hidden_sel[:, start:start + chunk, :]
        target_chunk = targets[:, start:start + chunk]
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint

            piece = checkpoint(_logp_chunk, hidden_chunk, target_chunk, head,
                               use_reentrant=False, preserve_rng_state=False)
        else:
            piece = _logp_chunk(hidden_chunk, target_chunk, head)
        pieces.append(piece)
    return torch.cat(pieces, dim=1)


def completion_mask_tensor(mask: list[int], device) -> torch.Tensor:
    return torch.tensor([mask], dtype=torch.float32, device=device)


def grpo_terms(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor | None,
    advantage: float,
    mask: torch.Tensor,
    epsilon: float = 0.2,
    beta: float = 0.04,
) -> dict:
    """Surrogate objective and k3 KL for one completion (tensors of shape ``[1, T]``)."""
    log_ratio = logp - old_logp
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * advantage
    surrogate = torch.minimum(unclipped, clipped)
    out = {
        "surrogate_sum": (surrogate * mask).sum(),
        "kl_sum": None,
        "tokens": mask.sum(),
        "ratio": ratio.detach(),
    }
    if ref_logp is not None and beta:
        log_r = logp - ref_logp
        kl = torch.exp(log_r) - log_r - 1.0
        out["kl_sum"] = (kl * mask).sum()
    return out
