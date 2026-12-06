# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Standalone W4/BT64 tiled SiLU backward parity with the existing backward paths."""

import importlib
import inspect
import os

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from fla.utils import IS_NVIDIA, device

pytestmark = pytest.mark.skipif(
    os.getenv('FLA_CONV_TILED_GPU_TEST') != '1' or not IS_NVIDIA,
    reason='requires NVIDIA and FLA_CONV_TILED_GPU_TEST=1',
)


def _assert_gradients(expected, actual, inputs):
    assert len(expected) == len(actual) == 3
    for name, ref, got, source in zip(('dx', 'dw', 'db'), expected, actual, inputs):
        if source is None:
            assert ref is None and got is None, name
            continue
        assert ref is not None and got is not None, name
        assert ref.shape == got.shape == source.shape, name
        assert ref.dtype == got.dtype == source.dtype, name
        assert ref.device == got.device == source.device, name
        assert torch.isfinite(ref).all() and torch.isfinite(got).all(), name
        # keep the prepare-SiLU test's strict gate, including when FLA_CI_ENV is enabled
        diff = ref.float() - got.float()
        rms = diff.square().mean().sqrt() / (ref.float().square().mean().sqrt() + 1e-8)
        assert diff.abs().max() <= 1e-6 or rms < .006, f'{name}: max={diff.abs().max().item()}, rms={rms.item()}'


def _check_backward(monkeypatch, x, dy, weight, bias, cu_seqlens, chunk_indices, prepare, block_d, num_warps,
                    split_halo=False):
    ops = importlib.import_module('fla.modules.conv.triton.ops')
    tiled = importlib.import_module('fla.modules.conv.triton.silu_backward_tiled')
    backward = inspect.unwrap(ops.causal_conv1d_bwd)
    monkeypatch.setenv('FLA_CONV_BWD_TILED_SILU', '0')
    monkeypatch.setenv('FLA_CONV_BWD_PREPARE_SILU', prepare)
    expected = backward(
        x=x,
        dy=dy,
        dht=None,
        weight=weight,
        bias=bias,
        residual=None,
        initial_state=None,
        activation='silu',
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        BT=64,
    )
    assert expected[3] is None and expected[4] is None
    actual = tiled._tiled_silu_backward(
        x=x,
        dy=dy,
        weight=weight,
        bias=bias,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=64,
        block_d=block_d,
        num_warps=num_warps,
        split_halo=split_halo,
    )
    _assert_gradients(expected[:3], actual, (x, weight, bias))
    return actual


@pytest.mark.parametrize('prepare', ['0', '1'], ids=['prepare0', 'prepare1'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32], ids=['bf16', 'fp32'])
@pytest.mark.parametrize('split_halo', [False, True], ids=['padded-halo', 'split-halo'])
@pytest.mark.parametrize(
    ('batch', 'lengths', 'channels', 'packed', 'strided', 'use_bias', 'scale', 'block_d', 'num_warps'),
    [
        pytest.param(1, (1,), 1, False, False, True, 1., 32, 4, id='dense-b1-t1-d1-bd32-w4'),
        pytest.param(2, (63,), 37, False, True, False, .01, 32, 8, id='dense-b2-t63-d37-strided-bd32-w8'),
        pytest.param(1, (64,), 64, False, False, False, .2, 64, 4, id='dense-b1-t64-d64-bd64-w4'),
        pytest.param(2, (65,), 65, False, True, True, 1., 64, 8, id='dense-b2-t65-d65-strided-bd64-w8'),
        pytest.param(1, (129,), 129, False, True, False, 4., 128, 4, id='dense-b1-t129-d129-strided-bd128-w4'),
        pytest.param(2, (257,), 137, False, False, True, 8., 128, 8, id='dense-b2-t257-d137-bd128-w8'),
        pytest.param(1, (0, 1, 0, 2, 3, 0), 37, True, True, True, .01, 32, 4, id='packed-tiny-strided-bd32-w4'),
        pytest.param(1, (0, 63, 0, 64, 65, 0), 33, True, False, False, .2, 32, 8, id='packed-tails-bd32-w8'),
        pytest.param(1, (1, 0, 129, 2, 0), 65, True, True, False, 1., 64, 4, id='packed-multichunk-strided-bd64-w4'),
        pytest.param(1, (0, 3, 64, 0, 1, 65, 0), 64, True, False, True, 4., 64, 8, id='packed-tails-bd64-w8'),
        pytest.param(1, (0, 1, 0, 2, 3, 0), 129, True, False, False, 8., 128, 4, id='packed-tiny-bd128-w4'),
        pytest.param(1, (2, 0, 127, 0, 129, 1, 0), 137, True, True, True, 1., 128, 8, id='packed-tails-strided-bd128-w8'),
    ],
)
def test_tiled_silu_backward(
    monkeypatch, prepare, dtype, batch, lengths, channels, packed, strided, use_bias, scale, block_d, num_warps, split_halo,
):
    from fla.ops.utils import prepare_chunk_indices

    torch.manual_seed(42)
    tokens = sum(lengths)
    if strided:
        x = (torch.randn(batch, tokens * 2, channels * 2, device=device, dtype=dtype) * scale)[:, ::2, ::2]
        dy = (torch.randn(batch, tokens * 2, channels * 3, device=device, dtype=dtype) * scale)[:, ::2, 1::3]
        assert not x.is_contiguous() and not dy.is_contiguous()
    else:
        x = torch.randn(batch, tokens, channels, device=device, dtype=dtype) * scale
        dy = torch.randn(batch, tokens, channels, device=device, dtype=dtype) * scale
    weight = torch.randn(channels, 4, device=device, dtype=dtype) * .2
    bias = torch.randn(channels, device=device, dtype=dtype) * scale if use_bias else None
    assert weight.is_contiguous() and (bias is None or bias.is_contiguous())
    cu_seqlens = chunk_indices = None
    if packed:
        assert batch == 1
        cu_cpu = torch.tensor([0, *lengths], dtype=torch.long).cumsum(0)
        cu_seqlens = cu_cpu.to(device)
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=64, cu_seqlens_cpu=cu_cpu)
    _check_backward(
        monkeypatch=monkeypatch,
        x=x,
        dy=dy,
        weight=weight,
        bias=bias,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        prepare=prepare,
        block_d=block_d,
        num_warps=num_warps,
        split_halo=split_halo,
    )


@pytest.mark.parametrize('prepare', ['0', '1'], ids=['prepare0', 'prepare1'])
@pytest.mark.parametrize('split_halo', [False, True], ids=['padded-halo', 'split-halo'])
def test_tiled_silu_backward_phantom_halo_overflow(monkeypatch, prepare, split_halo):
    """Invalid halo preactivations can overflow FP16; masking must follow the SiLU derivative."""
    torch.manual_seed(42)
    x = torch.full((1, 1, 1), 65504., device=device, dtype=torch.float16)
    dy = torch.ones_like(x)
    weight = torch.tensor([[0., 2., 2., 0.]], device=device, dtype=x.dtype)
    bias = torch.zeros(1, device=device, dtype=x.dtype)
    actual = _check_backward(
        monkeypatch=monkeypatch,
        x=x,
        dy=dy,
        weight=weight,
        bias=bias,
        cu_seqlens=None,
        chunk_indices=None,
        prepare=prepare,
        block_d=32,
        num_warps=4,
        split_halo=split_halo,
    )
    # the only valid preactivation is zero, so its SiLU derivative is exactly one half
    dx, dw, db = actual
    assert torch.equal(dx, torch.zeros_like(x))
    assert torch.equal(dw, torch.tensor([[0., 0., 0., 32752.]], device=device, dtype=x.dtype))
    assert torch.equal(db, torch.full_like(bias, .5))


@pytest.mark.parametrize('case', ['eligible', 'state', 'width3', 'activation', 'fp16', 'chunk32'])
def test_public_backward_dispatch_and_fallback(monkeypatch, case):
    ops = importlib.import_module('fla.modules.conv.triton.ops')
    tiled = importlib.import_module('fla.modules.conv.triton.silu_backward_tiled')
    backward = inspect.unwrap(ops.causal_conv1d_bwd)
    torch.manual_seed(42)
    dtype = torch.float16 if case == 'fp16' else torch.bfloat16
    x = torch.randn(1, 129, 37, device=device, dtype=dtype)
    dy = torch.randn_like(x)
    width = 3 if case == 'width3' else 4
    weight = torch.randn(37, width, device=device, dtype=dtype) * .2
    bias = torch.randn(37, device=device, dtype=dtype) * .2
    state = torch.randn(1, 37, width, device=device, dtype=dtype) if case == 'state' else None
    kw = dict(x=x, dy=dy, weight=weight, bias=bias, residual=x, initial_state=state,
              dht=torch.randn_like(state) if state is not None else None,
              activation=None if case == 'activation' else 'silu', BT=32 if case == 'chunk32' else 64)
    monkeypatch.setenv('FLA_CONV_BWD_PREPARE_SILU', '1')
    monkeypatch.setenv('FLA_CONV_BWD_TILED_SILU', '0')
    expected = backward(**kw)
    original = tiled._tiled_silu_backward
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs.get('split_halo'))
        return original(*args, **kwargs)

    monkeypatch.setattr(tiled, '_tiled_silu_backward', counted)
    monkeypatch.setenv('FLA_CONV_BWD_TILED_SILU', '1')
    actual = backward(**kw)
    assert calls == ([True] if case == 'eligible' else [])
    assert actual[3] is dy
    _assert_gradients(expected[:3], actual[:3], (x, weight, bias))
    if case != 'eligible':
        for a, b in zip(actual, expected):
            assert a is None if b is None else torch.equal(a, b)


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('reentrant', [False, True])
def test_public_checkpoint_gradients(monkeypatch, packed, reentrant):
    from fla.modules.conv import causal_conv1d

    torch.manual_seed(42)
    x = torch.randn(1, 129, 37, device=device, dtype=torch.bfloat16)
    weight = torch.randn(37, 4, device=device, dtype=x.dtype) * .2
    bias = torch.randn(37, device=device, dtype=x.dtype) * .2
    cu = torch.tensor([0, 1, 64, 129], device=device, dtype=torch.long) if packed else None
    dy = torch.randn_like(x)
    results = []
    monkeypatch.setenv('FLA_CONV_BWD_PREPARE_SILU', '1')
    for mode in ('0', '1'):
        monkeypatch.setenv('FLA_CONV_BWD_TILED_SILU', mode)
        inputs = [t.detach().clone().requires_grad_() for t in (x, weight, bias)]

        def forward(a, w, b):
            return causal_conv1d(a, w, b, activation='silu', cu_seqlens=cu, backend='triton')[0]

        out = checkpoint(forward, *inputs, use_reentrant=reentrant)
        out.backward(dy)
        results.append((out, tuple(t.grad for t in inputs)))
    assert torch.equal(results[0][0], results[1][0])
    _assert_gradients(results[0][1], results[1][1], (x, weight, bias))
