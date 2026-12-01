"""CPU-only mathematical checks against the vendored upstream adapter layers."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


UPSTREAM_SRC = Path(__file__).resolve().parents[1] / "src" / "peft-0.5.0" / "src"
sys.path.insert(0, str(UPSTREAM_SRC))

import peft.tuners.lora as lora  # noqa: E402
import peft.tuners.melora as melora  # noqa: E402


def _check_upstream():
    # Never silently test an unrelated installed version of PEFT.
    for module in (lora, melora):
        assert Path(module.__file__).resolve().is_relative_to(UPSTREAM_SRC.resolve())


def _melora(ranks, alphas, in_features=12, out_features=8):
    _check_upstream()
    return melora.Linear(
        "default", in_features, out_features, r=ranks, lora_alpha=alphas,
        lora_dropout=0.0, bias=False,
    ).double()


def _randomize_adapters(layer):
    with torch.no_grad():
        for a, b in zip(layer.lora_A, layer.lora_B):
            a.weight.normal_()
            b.weight.normal_()


@pytest.mark.parametrize("ranks,alphas", [([1, 1], [2, 2]), ([1, 2], [3, 8]), ([2, 2, 2, 2], [1, 2, 3, 4])])
def test_melora_matches_independent_block_diagonal_forward_and_gradients(ranks, alphas):
    torch.manual_seed(42)
    layer = _melora(ranks, alphas)
    _randomize_adapters(layer)
    x = torch.randn(2, 3, 12, dtype=torch.double, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    a_ref = [a.weight.detach().clone().requires_grad_() for a in layer.lora_A]
    b_ref = [b.weight.detach().clone().requires_grad_() for b in layer.lora_B]

    # Build the full update explicitly, rather than using the layer's slicing logic.
    blocks = [(b @ a) * (alpha / rank) for a, b, alpha, rank in zip(a_ref, b_ref, alphas, ranks)]
    delta = torch.block_diag(*blocks)
    expected = F.linear(x_ref, layer.weight.detach() + delta)
    actual = layer(x)
    torch.testing.assert_close(actual, expected)

    upstream_grad = torch.randn_like(actual)
    actual.backward(upstream_grad)
    expected.backward(upstream_grad)
    torch.testing.assert_close(x.grad, x_ref.grad)
    for actual_a, actual_b, expected_a, expected_b in zip(layer.lora_A, layer.lora_B, a_ref, b_ref):
        torch.testing.assert_close(actual_a.weight.grad, expected_a.grad)
        torch.testing.assert_close(actual_b.weight.grad, expected_b.grad)
    assert layer.weight.grad is None


@pytest.mark.parametrize("rank,alpha", [(1, 3), (3, 6)])
def test_single_block_matches_upstream_lora_forward_and_gradients(rank, alpha):
    torch.manual_seed(42)
    me = _melora([rank], [alpha])
    plain = lora.Linear("default", 12, 8, r=rank, lora_alpha=alpha, lora_dropout=0.0, bias=False).double()
    _randomize_adapters(me)
    with torch.no_grad():
        plain.weight.copy_(me.weight)
        plain.lora_A["default"].weight.copy_(me.lora_A[0].weight)
        plain.lora_B["default"].weight.copy_(me.lora_B[0].weight)
    x_me = torch.randn(2, 3, 12, dtype=torch.double, requires_grad=True)
    x_lora = x_me.detach().clone().requires_grad_()
    y_me, y_lora = me(x_me), plain(x_lora)
    torch.testing.assert_close(y_me, y_lora)
    upstream_grad = torch.randn_like(y_me)
    y_me.backward(upstream_grad)
    y_lora.backward(upstream_grad)
    torch.testing.assert_close(x_me.grad, x_lora.grad)
    torch.testing.assert_close(me.lora_A[0].weight.grad, plain.lora_A["default"].weight.grad)
    torch.testing.assert_close(me.lora_B[0].weight.grad, plain.lora_B["default"].weight.grad)
    assert me.weight.grad is None and plain.weight.grad is None


def test_zero_initialization_and_adapter_parameter_count():
    torch.manual_seed(42)
    ranks = [1, 2, 1, 2]
    layer = _melora(ranks, [2, 4, 2, 4])
    x = torch.randn(2, 3, 12, dtype=torch.double)
    assert all(torch.count_nonzero(b.weight).item() == 0 for b in layer.lora_B)
    assert all(torch.count_nonzero(a.weight).item() > 0 for a in layer.lora_A)
    torch.testing.assert_close(layer(x), F.linear(x, layer.weight))
    # Each block maps 12/4 inputs to r, then r to 8/4 outputs.
    expected_count = sum(ranks) * (12 // len(ranks) + 8 // len(ranks))
    adapter_params = list(layer.lora_A.parameters()) + list(layer.lora_B.parameters())
    assert sum(p.numel() for p in adapter_params) == expected_count
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == expected_count
    assert not layer.weight.requires_grad
