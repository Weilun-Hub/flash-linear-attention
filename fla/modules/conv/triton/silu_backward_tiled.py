# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Experimental stateless convolution backward with tile-local SiLU gradients."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_local_gradient(
    PX, PG, BIAS, channels, weights, base, length, XT, XD, GT, GD,
    D: tl.constexpr, W: tl.constexpr, BD: tl.constexpr,
    BG: tl.constexpr, ACTIVE: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    local = tl.arange(0, BG)
    tokens = base + local
    active = (local < ACTIVE) & (tokens < length)
    taps = tl.arange(0, 4)
    value = tl.full((BG, BD), 0, tl.float32)
    for shift in tl.static_range(-W + 1, 1):
        positions = tokens + shift
        sample = tl.load(
            PX + positions[:, None] * XT + channels[None, :] * XD,
            ((positions >= 0) & (positions < length) & (local < ACTIVE))[:, None]
            & (channels < D)[None, :],
            other=0,
        ).to(tl.float32)
        sample *= tl.sum(weights * (taps == shift + W - 1), 1)
        value += sample
    if HAS_BIAS:
        value += tl.load(BIAS + channels, channels < D, other=0).to(tl.float32)
    value = tl.cast(value, PX.dtype.element_ty, fp_downcast_rounding='rtne').to(tl.float32)
    incoming = tl.load(
        PG + tokens[:, None] * GT + channels[None, :] * GD,
        active[:, None] & (channels < D)[None, :],
        other=0,
    ).to(tl.float32)
    sig = tl.sigmoid(value)
    prepared = incoming * sig * (1 + value * (1 - sig))
    # Phantom halo tokens must be zero even if their preactivation overflows.
    return tl.where(active[:, None] & (channels < D)[None, :], prepared, 0)


@triton.jit
def _tiled_silu_backward_kernel(
    X, DY, WEIGHT, BIAS, DX, DW, DB, CU, INDICES,
    T, XN, XT, XD, GN, GT, GD, DN, DT, DD,
    D: tl.constexpr, W: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    BG: tl.constexpr, PACKED: tl.constexpr, HAS_BIAS: tl.constexpr,
    SPLIT_HALO: tl.constexpr = False,
    DIRECT_HALO: tl.constexpr = False,
):
    cd = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    partial = batch * tl.num_programs(1) + chunk
    if PACKED:
        seq = tl.load(INDICES + chunk * 2).to(tl.int64)
        chunk = tl.load(INDICES + chunk * 2 + 1).to(tl.int64)
        bos = tl.load(CU + seq).to(tl.int64)
        length = tl.load(CU + seq + 1).to(tl.int64) - bos
        px, pg, pdx = X + bos * XT, DY + bos * GT, DX + bos * DT
    else:
        length = T
        px, pg, pdx = X + batch * XN, DY + batch * GN, DX + batch * DN
    channels = cd * BD + tl.arange(0, BD)
    taps = tl.arange(0, 4)
    weights = tl.load(
        WEIGHT + channels[:, None] * W + taps, (channels < D)[:, None], other=0,
    ).to(tl.float32)
    if SPLIT_HALO:
        prepared = _prepare_local_gradient(
            px, pg, BIAS, channels, weights, chunk * BT, length, XT, XD, GT, GD,
            D, W, BD, BT, BT, HAS_BIAS,
        )
        halo = _prepare_local_gradient(
            px, pg, BIAS, channels, weights, chunk * BT + BT, length, XT, XD, GT, GD,
            D, W, BD, 4, W - 1, HAS_BIAS,
        )
        if DIRECT_HALO:
            # A halo smaller than the thread count trips Triton's gather
            # locality pass. Direct selection keeps these layouts usable.
            even, odd = tl.split(tl.trans(halo).reshape((BD, 2, 2)))
            halo0, halo2 = tl.split(even)
            halo1, _ = tl.split(odd)
    else:
        prepared = _prepare_local_gradient(
            px, pg, BIAS, channels, weights, chunk * BT, length, XT, XD, GT, GD,
            D, W, BD, BG, BT + W - 1, HAS_BIAS,
        )
    row = tl.arange(0, BT)
    output_tokens = chunk * BT + row
    mask = (output_tokens < length)[:, None] & (channels < D)[None, :]
    inputs = tl.load(
        px + output_tokens[:, None] * XT + channels[None, :] * XD, mask, other=0,
    ).to(tl.float32)
    dx = tl.zeros((BT, BD), tl.float32)
    for tap in tl.static_range(W):
        if SPLIT_HALO:
            if tap == 0:
                grad = prepared
            else:
                indices = tl.broadcast_to(((row + tap) % BT)[:, None], (BT, BD))
                if DIRECT_HALO:
                    edge = tl.where(
                        (row + tap == BT)[:, None],
                        halo0[None, :],
                        tl.where((row + tap == BT + 1)[:, None], halo1[None, :], halo2[None, :]),
                    )
                    grad = tl.where((row + tap < BT)[:, None], tl.gather(prepared, indices, 0), edge)
                else:
                    edge_indices = tl.broadcast_to(((row + tap) % 4)[:, None], (BT, BD))
                    # Let the main-tile gather establish the compiler's layout.
                    grad = tl.where(
                        (row + tap < BT)[:, None],
                        tl.gather(prepared, indices, 0),
                        tl.gather(halo, edge_indices, 0),
                    )
        else:
            indices = tl.broadcast_to((row + tap)[:, None], (BT, BD))
            grad = tl.gather(prepared, indices, 0)
        dw = tl.sum(grad * inputs, 0)
        tl.store(DW + partial * D * W + channels * W + W - tap - 1, dw, channels < D)
        if HAS_BIAS and tap == 0:
            tl.store(DB + partial * D + channels, tl.sum(grad, 0), channels < D)
        dx += grad * tl.sum(weights * (taps == W - tap - 1), 1)
    tl.store(
        pdx + output_tokens[:, None] * DT + channels[None, :] * DD,
        tl.cast(dx, DX.dtype.element_ty, fp_downcast_rounding='rtne'),
        mask,
    )


def _tiled_silu_backward(x, dy, weight, bias, cu_seqlens, chunk_indices, chunk_size=64, *,
                         block_d=32, num_warps=4, split_halo=False):
    """Return dx/dw/db without a full prepared-gradient tensor (stateless W4)."""
    b, t, d = x.shape
    if weight.shape != (d, 4) or chunk_size != 64:
        raise ValueError('Tiled SiLU backward requires W=4 and BT=64')
    if cu_seqlens is not None and (b != 1 or chunk_indices is None):
        raise ValueError('Packed tiled backward requires batch 1 and chunk indices')
    nt = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(t, chunk_size)
    dx = torch.empty_like(x)
    dw = torch.empty((b * nt, d, 4), dtype=torch.float32, device=x.device)
    db = torch.empty((b * nt, d), dtype=torch.float32, device=x.device) if bias is not None else None
    if nt:
        _tiled_silu_backward_kernel[(triton.cdiv(d, block_d), nt, b)](
            x, dy, weight, bias, dx, dw, db, cu_seqlens, chunk_indices,
            t, *x.stride(), *dy.stride(), *dx.stride(), D=d, W=4, BT=chunk_size,
            BD=block_d, BG=triton.next_power_of_2(chunk_size + 3),
            PACKED=cu_seqlens is not None, HAS_BIAS=bias is not None,
            SPLIT_HALO=split_halo, DIRECT_HALO=4 * block_d < 32 * num_warps, num_warps=num_warps,
        )
    return dx, dw.sum(0).to(weight), db.sum(0).to(bias) if db is not None else None
