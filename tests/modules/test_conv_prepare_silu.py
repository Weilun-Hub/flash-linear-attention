# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Prepared SiLU gradients: stateless parity and stateful fallback."""

import importlib
import inspect
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv('FLA_CONV_PREPARE_GPU_TEST') != '1' or not torch.cuda.is_available(),
    reason='requires CUDA and FLA_CONV_PREPARE_GPU_TEST=1',
)


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('states', [False, True])
@pytest.mark.parametrize('width', [3, 4, 8, 9])
@pytest.mark.parametrize('activation', ['silu', None])
def test_prepare_silu_gradients(monkeypatch, packed, states, width, activation):
    ops = importlib.import_module('fla.modules.conv.triton.ops')
    prep = importlib.import_module('fla.modules.conv.triton.silu_backward')
    backward = inspect.unwrap(ops.causal_conv1d_bwd)
    torch.manual_seed(42)
    b, t, d = (1 if packed else 2), 129, 37
    x = torch.randn(b, t, d * 2, device='cuda', dtype=torch.bfloat16)[..., ::2]
    dy = torch.randn(b, t, d * 2, device='cuda', dtype=x.dtype)[..., ::2]
    cu = torch.tensor([0, 1, 63, 129], device='cuda') if packed else None
    n = 3 if packed else b
    initial = torch.randn(n, d, width, device='cuda', dtype=x.dtype) if states else None
    kw = dict(x=x, dy=dy, weight=torch.randn(d, width, device='cuda', dtype=x.dtype) * .2,
              bias=torch.randn(d, device='cuda', dtype=x.dtype), residual=torch.randn_like(x),
              initial_state=initial, dht=torch.randn_like(initial) if states else None,
              activation=activation, cu_seqlens=cu)
    monkeypatch.setenv('FLA_CONV_BWD_PREPARE_SILU', '0')
    expected = backward(**kw)
    calls = []
    original = prep._prepare_silu_gradient

    def counted(*a, **k):
        out = original(*a, **k)
        calls.append(out.dtype)
        return out

    monkeypatch.setattr(prep, '_prepare_silu_gradient', counted)
    monkeypatch.setenv('FLA_CONV_BWD_PREPARE_SILU', '1')
    actual = backward(**kw)
    enabled = not states and width <= 8 and activation == 'silu'
    assert calls == ([torch.float32] if enabled else [])
    assert actual[3] is dy  # residual gradient must remain the original dy
    for ref, got in zip(expected, actual):
        if ref is None:
            assert got is None
            continue
        assert ref.shape == got.shape and ref.dtype == got.dtype
        assert torch.isfinite(ref).all() and torch.isfinite(got).all()
        diff = ref.float() - got.float()
        rms = diff.square().mean().sqrt() / (ref.float().square().mean().sqrt() + 1e-8)
        assert diff.abs().max() <= 1e-6 or rms < .006
    torch.cuda.synchronize()
