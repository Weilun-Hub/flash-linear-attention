# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Stateless convolution preactivation and SiLU gradient preparation."""

import torch
import triton
import triton.language as tl

from fla.ops.utils.cache import fla_cache_autotune
from fla.utils import autotune_cache_kwargs


@fla_cache_autotune(
    configs=[triton.Config({'BD': bd}, num_warps=warps)
             for bd in (32, 64, 128) for warps in (4, 8)],
    key=['D', 'W'],
    **autotune_cache_kwargs,
)
@triton.jit
def _prepare_silu_gradient_kernel(
    X, DY, WEIGHT, BIAS, OUT, CU, INDICES,
    T, XN, XT, XD, GN, GT, GD,
    D: tl.constexpr, W: tl.constexpr, BW: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr,
    PACKED: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    cd, ct, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if PACKED:
        seq = tl.load(INDICES + ct * 2).to(tl.int32)
        ct = tl.load(INDICES + ct * 2 + 1).to(tl.int32)
        bos = tl.load(CU + seq).to(tl.int64)
        T = tl.load(CU + seq + 1).to(tl.int64) - bos
        px, pg = X + bos * XT, DY + bos * GT
    else:
        bos = batch.to(tl.int64) * T
        px, pg = X + batch.to(tl.int64) * XN, DY + batch.to(tl.int64) * GN
    channels = cd * BD + tl.arange(0, BD)
    tokens = ct.to(tl.int64) * BT + tl.arange(0, BT)
    taps = tl.arange(0, BW) + W - BW
    weights = tl.load(WEIGHT + channels[:, None] * W + taps,
                      (channels < D)[:, None] & (taps >= 0), other=0).to(tl.float32)
    value = tl.full((BT, BD), 0, tl.float32)
    # Match the existing forward reduction and its stored-preactivation rounding.
    for shift in tl.static_range(-W + 1, 1):
        positions = tokens + shift
        sample = tl.load(px + positions[:, None] * XT + channels[None, :] * XD,
                         ((positions >= 0) & (positions < T))[:, None] & (channels < D)[None, :],
                         other=0).to(tl.float32)
        sample *= tl.sum(weights * (taps == shift + W - 1), 1)
        value += sample
    if HAS_BIAS:
        value += tl.load(BIAS + channels, channels < D, other=0).to(tl.float32)
    value = tl.cast(value, X.dtype.element_ty, fp_downcast_rounding='rtne').to(tl.float32)
    mask = (tokens < T)[:, None] & (channels < D)[None, :]
    grad = tl.load(pg + tokens[:, None] * GT + channels[None, :] * GD, mask, other=0).to(tl.float32)
    sig = tl.sigmoid(value)
    grad = grad * sig * (1 + value * (1 - sig))
    tl.store(OUT + (bos + tokens[:, None]) * D + channels[None, :], grad, mask)


def _prepare_silu_gradient(x, dy, weight, bias, cu_seqlens, chunk_indices, chunk_size):
    """Prepare FP32 activation gradients without retaining preactivations."""
    b, t, d = x.shape
    w = weight.shape[1]
    nt = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(t, chunk_size)
    out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _prepare_silu_gradient_kernel[lambda meta: (triton.cdiv(d, meta['BD']), nt, b)](
        x, dy, weight, bias, out, cu_seqlens, chunk_indices,
        t, *x.stride(), *dy.stride(), D=d, W=w, BW=triton.next_power_of_2(w), BT=chunk_size,
        PACKED=cu_seqlens is not None, HAS_BIAS=bias is not None,
    )
    return out
