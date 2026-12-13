"""Sampling GRPO groups.

One prompt -> ``G`` completions. The paper samples ``G=6`` candidates per question and
computes a group-relative advantage, so the only thing the trainer needs back from sampling
is the token ids (the old-policy log-probabilities are taken from the same forward pass that
computes the loss -- see :mod:`rsql.training.grpo` for why that is exact when each batch is
used for a single update).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

__all__ = ["Rollout", "sample_group", "greedy_complete"]


@dataclass
class Rollout:
    prompt_ids: list[int]
    completion_ids: list[int]
    mask: list[int]
    text: str
    truncated: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def input_ids(self) -> list[int]:
        return list(self.prompt_ids) + list(self.completion_ids)

    @property
    def n_tokens(self) -> int:
        return sum(self.mask)


def _completion_mask(token_ids: list[int], eos_id: int | None, truncated: bool) -> list[int]:
    mask = []
    seen_eos = False
    for token in token_ids:
        if seen_eos:
            mask.append(0)
            continue
        mask.append(1)
        if eos_id is not None and token == eos_id:
            seen_eos = True
    if truncated and not seen_eos:
        return [1] * len(token_ids)
    return mask


def sample_group(
    model,
    tokenizer,
    prompt_token_ids: list[int],
    group_size: int = 6,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    device: torch.device | None = None,
) -> list[Rollout]:
    """Sample ``group_size`` completions for one prompt."""
    device = device or next(model.parameters()).device
    input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    do_sample = temperature is not None and temperature > 0
    eos_id = tokenizer.eos_token_id

    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature) if do_sample else None,
            top_p=float(top_p) if do_sample else None,
            top_k=0 if do_sample else None,
            num_return_sequences=int(group_size),
            pad_token_id=tokenizer.pad_token_id or eos_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
    prompt_len = input_ids.shape[1]
    rollouts: list[Rollout] = []
    for row in generated:
        new_tokens = row[prompt_len:].tolist()
        truncated = len(new_tokens) >= int(max_new_tokens) and (
            eos_id is None or eos_id not in new_tokens
        )
        mask = _completion_mask(new_tokens, eos_id, truncated)
        # drop everything after the first EOS so sequences are tight
        keep = sum(mask)
        new_tokens = new_tokens[:keep]
        mask = mask[:keep]
        rollouts.append(
            Rollout(
                prompt_ids=list(prompt_token_ids),
                completion_ids=new_tokens,
                mask=mask,
                text=tokenizer.decode(new_tokens, skip_special_tokens=True),
                truncated=truncated,
            )
        )
    return rollouts


def greedy_complete(
    model,
    tokenizer,
    prompt_token_ids: list[int],
    max_new_tokens: int = 512,
    device: torch.device | None = None,
) -> str:
    """Deterministic single completion (used by the inference runner)."""
    rollouts = sample_group(
        model, tokenizer, prompt_token_ids, group_size=1,
        max_new_tokens=max_new_tokens, temperature=0.0, device=device,
    )
    return rollouts[0].text if rollouts else ""
