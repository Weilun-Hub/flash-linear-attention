# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Optional prescan launch reuse across variable packed-sequence geometries."""

import logging
import os
import time
from collections import OrderedDict

logger = logging.getLogger(__name__)
_CONFIGS = OrderedDict()


def _signature(kernel, direction, kwargs):
    constants = ('H', 'HV', 'K', 'V', 'BT', 'BK1', 'MULTI_SEQS', 'USE_BG', 'AFFINE_CHAIN_PRECISION')
    tensors = tuple((name, str(value.dtype), str(value.device)) for name, value in sorted(kwargs.items())
                    if hasattr(value, 'dtype') and hasattr(value, 'device'))
    return (id(kernel), direction, tuple((key, kwargs.get(key)) for key in constants), tensors,
            os.getenv('TRITON_F32_DEFAULT'))


def _autotuner(kernel):
    current = kernel
    while current is not None:
        if hasattr(current, 'configs') and hasattr(current, 'cache'):
            return current
        current = getattr(current, 'fn', None)
    raise RuntimeError('Expected a Triton autotuner for the intra-card prescan')


def launch_prescan(kernel, direction, grid, **kwargs):
    mode = os.getenv('FLA_INTRACARD_PRESCAN_TUNE_ONCE', '0')
    if mode not in ('0', '1'):
        raise ValueError('FLA_INTRACARD_PRESCAN_TUNE_ONCE must be 0 or 1')
    if mode == '0':
        return kernel[grid](**kwargs)
    if direction not in ('forward', 'backward') or not kwargs.get('MULTI_SEQS'):
        raise ValueError('Prescan launch reuse requires a forward/backward MULTI_SEQS scan')
    signature = _signature(kernel, direction, kwargs)
    entry = _CONFIGS.get(signature)
    geometry = (kwargs['T'], kwargs['N'])
    if entry is None:
        tuner = _autotuner(kernel)
        started = time.perf_counter()
        result = kernel[grid](**kwargs)
        config = tuner.best_config
        if config.pre_hook is not None:
            raise RuntimeError('Prescan launch reuse does not support configuration pre-hooks')
        # These prescans use the ordinary BLOCK_SIZE/warps/stages candidate sets.
        if set(config.kwargs) != {'BLOCK_SIZE'}:
            raise RuntimeError(f'Unexpected prescan configuration: {config.kwargs}')
        from triton.runtime import JITFunction
        jit = tuner.fn
        while not isinstance(jit, JITFunction):
            jit = jit.fn
        entry = dict(jit=jit, kwargs=dict(config.kwargs), num_warps=config.num_warps,
                     num_stages=config.num_stages, geometries={geometry}, calls=1)
        _CONFIGS[signature] = entry
        if len(_CONFIGS) > 128:
            _CONFIGS.popitem(last=False)
        logger.warning('INTRACARD_PRESCAN_TUNED rank=%s direction=%s T=%s N=%s wall_ms=%.1f config=%s warps=%s stages=%s',
                       os.getenv('RANK', '?'), direction, *geometry, (time.perf_counter() - started) * 1000,
                       entry['kwargs'], entry['num_warps'], entry['num_stages'])
        return result
    _CONFIGS.move_to_end(signature)
    entry['calls'] += 1
    if geometry not in entry['geometries'] and len(entry['geometries']) < 8:
        entry['geometries'].add(geometry)
        logger.warning('INTRACARD_PRESCAN_REUSED rank=%s direction=%s T=%s N=%s calls=%s config=%s',
                       os.getenv('RANK', '?'), direction, *geometry, entry['calls'], entry['kwargs'])
    launch = dict(kwargs)
    launch.update(entry['kwargs'], num_warps=entry['num_warps'], num_stages=entry['num_stages'])
    # Preserve the heuristics on the decorated kernels when bypassing autotuning.
    launch.update(USE_G=kwargs.get('g') is not None, USE_GK=kwargs.get('gk') is not None,
                  IS_VARLEN=kwargs.get('cu_seqlens') is not None)
    if direction == 'forward':
        launch['USE_BG'] = kwargs.get('bg') is not None
    return entry['jit'][grid](**launch)
