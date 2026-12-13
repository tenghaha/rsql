"""End-to-end gradient check on a tiny randomly-initialised Qwen2 model (CPU, seconds).

The GPU smoke run can easily produce an all-zero reward group (the 3B model spends its whole
token budget on reasoning), which means the grad path is never exercised. This test builds a
2-layer Qwen2 with a 64-token vocabulary instead, so the whole GRPO micro-step -- chunked LM
head, k3 KL against a reference, advantage weighting, backward, optimiser step -- runs
deterministically and quickly without a GPU or a download.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from rsql.training.loss import completion_logprobs, grpo_terms  # noqa: E402


def _tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()
    return model


def _tokens(prompt_len: int = 8, completion_len: int = 6):
    torch.manual_seed(0)
    ids = torch.randint(0, 64, (1, prompt_len + completion_len))
    return ids, torch.ones_like(ids), prompt_len


def test_completion_logprobs_shape_and_backward():
    model = _tiny_model()
    ids, attn, prompt_len = _tokens()
    logp = completion_logprobs(model, ids, attn, prompt_len, chunk=3, use_checkpoint=True)
    assert logp.shape == (1, ids.shape[1] - prompt_len)
    assert torch.isfinite(logp).all()

    loss = -logp.mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients reached the model"
    assert all(torch.isfinite(g).all() for g in grads)


def test_chunking_does_not_change_logprobs():
    model = _tiny_model()
    ids, attn, prompt_len = _tokens(completion_len=7)
    with torch.no_grad():
        whole = completion_logprobs(model, ids, attn, prompt_len, chunk=64, use_checkpoint=False)
        piecewise = completion_logprobs(model, ids, attn, prompt_len, chunk=2, use_checkpoint=False)
    assert torch.allclose(whole, piecewise, atol=1e-5)


def test_full_grpo_micro_step_moves_parameters():
    model = _tiny_model()
    ids, attn, prompt_len = _tokens()
    mask = torch.ones((1, ids.shape[1] - prompt_len))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]

    logp = completion_logprobs(model, ids, attn, prompt_len, chunk=3, use_checkpoint=True)
    with torch.no_grad():
        ref = completion_logprobs(model, ids, attn, prompt_len, chunk=3, use_checkpoint=False)
    terms = grpo_terms(logp, logp.detach(), ref, advantage=1.0, mask=mask, epsilon=0.2, beta=0.04)
    loss = -terms["surrogate_sum"] + 0.04 * terms["kl_sum"]
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

    changed = [not torch.equal(a, b) for a, b in zip(before, model.parameters())]
    assert any(changed), "the optimiser step changed nothing"


def test_kl_is_zero_for_identical_policies_and_positive_for_a_diverged_reference():
    model = _tiny_model()
    ids, attn, prompt_len = _tokens()
    mask = torch.ones((1, ids.shape[1] - prompt_len))
    logp = completion_logprobs(model, ids, attn, prompt_len, chunk=8, use_checkpoint=False).detach()
    same = grpo_terms(logp, logp, logp.clone(), 1.0, mask, epsilon=0.2, beta=0.04)
    assert float(same["kl_sum"]) == pytest.approx(0.0, abs=1e-6)
    diverged = grpo_terms(logp, logp, logp - 0.7, 1.0, mask, epsilon=0.2, beta=0.04)
    assert float(diverged["kl_sum"]) > 0


def test_lora_wraps_the_tiny_model():
    from peft import LoraConfig, get_peft_model

    model = _tiny_model()
    config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                        task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert 0 < len(trainable) < 20
    ids, attn, prompt_len = _tokens()
    logp = completion_logprobs(model, ids, attn, prompt_len, chunk=4, use_checkpoint=True)
    assert torch.isfinite(logp).all()
    loss = -logp.mean()
    loss.backward()
    assert any(p.grad is not None for p in trainable)

    with model.disable_adapter():
        ref = completion_logprobs(model, ids, attn, prompt_len, chunk=4, use_checkpoint=False)
    assert ref.shape == logp.shape
