"""GRPO objective math, checked against hand-computed values."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from rsql.training.loss import _logp_chunk, grpo_terms, unwrap_for_logprobs  # noqa: E402


def test_ratio_starts_at_one_and_surrogate_is_the_advantage():
    logp = torch.tensor([[-0.5, -1.0, -2.0]], dtype=torch.float32)
    mask = torch.ones_like(logp)
    terms = grpo_terms(logp, logp.detach().clone(), None, advantage=2.0, mask=mask,
                       epsilon=0.2, beta=0.0)
    # ratio == 1 -> min(1*A, clip(1)*A) == A per token
    assert float(terms["surrogate_sum"]) == pytest.approx(2.0 * 3)
    assert terms["kl_sum"] is None


def test_clipping_bounds_the_surrogate():
    # ratio = 1.5 on every token, advantage 1 -> clipped to 1.2
    logp = torch.tensor([[math.log(1.5)]], dtype=torch.float32)
    old = torch.zeros_like(logp)
    terms = grpo_terms(logp, old, None, advantage=1.0, mask=torch.ones_like(logp),
                       epsilon=0.2, beta=0.0)
    assert float(terms["surrogate_sum"]) == pytest.approx(1.2)


def test_clipping_is_inactive_inside_the_trust_region():
    logp = torch.tensor([[math.log(1.1)]], dtype=torch.float32)
    old = torch.zeros_like(logp)
    terms = grpo_terms(logp, old, None, advantage=1.0, mask=torch.ones_like(logp),
                       epsilon=0.2, beta=0.0)
    assert float(terms["surrogate_sum"]) == pytest.approx(1.1)


def test_kl_k3_is_zero_when_policies_agree_and_positive_otherwise():
    logp = torch.tensor([[-1.0, -2.0]], dtype=torch.float32)
    same = grpo_terms(logp, logp, logp.clone(), advantage=1.0,
                      mask=torch.ones_like(logp), epsilon=0.2, beta=0.04)
    assert float(same["kl_sum"]) == pytest.approx(0.0, abs=1e-6)

    ref_lower = logp - 0.5  # pi_ref puts less mass on the sampled tokens
    different = grpo_terms(logp, logp, ref_lower, advantage=1.0,
                           mask=torch.ones_like(logp), epsilon=0.2, beta=0.04)
    # k3 estimate: (r-1) - log r with r = e^{-0.5}
    expected = (math.exp(-0.5) - 1.0) + 0.5
    assert float(different["kl_sum"]) == pytest.approx(2 * expected, rel=1e-6)
    assert float(different["kl_sum"]) > 0


def test_negative_advantage_inverts_the_gradient_direction():
    logp = torch.tensor([[-1.0]], dtype=torch.float32, requires_grad=True)
    mask = torch.ones_like(logp)
    terms = grpo_terms(logp, logp.detach(), None, advantage=-1.0, mask=mask,
                       epsilon=0.2, beta=0.0)
    loss = -terms["surrogate_sum"]
    loss.backward()
    # A<0 -> the objective pushes the sampled tokens' probability down
    assert float(logp.grad) == pytest.approx(1.0)


def test_mask_ignores_padding_tokens():
    logp = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    terms = grpo_terms(logp, logp, None, advantage=3.0, mask=mask, epsilon=0.2, beta=0.0)
    assert float(terms["surrogate_sum"]) == pytest.approx(6.0)
    assert float(terms["tokens"]) == 2.0


def test_logp_chunk_matches_manual_log_softmax():
    torch.manual_seed(0)
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    weights = torch.randn(4, 5)
    targets = torch.tensor([[0, 3, 4]])

    class Head:
        def __call__(self, h):
            return h @ weights

    logp = _logp_chunk(hidden, targets, Head())
    manual = torch.log_softmax(hidden @ weights, dim=-1)
    expected = manual.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(logp, expected, atol=1e-6)


def test_unwrap_rejects_objects_without_head():
    with pytest.raises(TypeError):
        unwrap_for_logprobs(object())
