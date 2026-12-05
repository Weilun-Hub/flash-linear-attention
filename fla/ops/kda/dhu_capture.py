"""Bounded opt-in post-CP diagnostic capture; never enabled by default."""
import os
from pathlib import Path

_seen = 0
_saved = 0
_reported = False


def begin_capture(values):
    global _seen, _saved, _reported
    directory = os.getenv('FLA_KDA_DHU_CAPTURE_DIR')
    import torch

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else int(os.getenv('RANK', '0'))
    ranks = {int(x) for x in os.getenv('FLA_KDA_DHU_CAPTURE_RANKS', '8').split(',')}
    if rank in ranks and not _reported:
        print(f'KDA_DHU_CAPTURE_STATUS rank={rank} enabled={bool(directory)} '
              f'directory={directory!r} source={__file__} '
              f'skip={os.getenv("FLA_KDA_DHU_CAPTURE_SKIP", "20")} '
              f'limit={os.getenv("FLA_KDA_DHU_CAPTURE_LIMIT", "1")} '
              f'require_dht={os.getenv("FLA_KDA_DHU_CAPTURE_REQUIRE_DHT", "1")} '
              f'cp_present={values.get("cp_context") is not None} '
              f'dht_present={values.get("dht") is not None}', flush=True)
        _reported = True
    if not directory:
        return None
    if rank not in ranks or _saved >= int(os.getenv('FLA_KDA_DHU_CAPTURE_LIMIT', '1')):
        return None
    _seen += 1
    if _seen <= int(os.getenv('FLA_KDA_DHU_CAPTURE_SKIP', '20')):
        return None
    if os.getenv('FLA_KDA_DHU_CAPTURE_REQUIRE_DHT', '1') == '1' and values['dht'] is None:
        if _seen in (int(os.getenv('FLA_KDA_DHU_CAPTURE_SKIP', '20')) + 1, 100, 1000):
            print(f'KDA_DHU_CAPTURE_SKIPPED rank={rank} call={_seen} reason=dht_none', flush=True)
        return None
    if values['use_graph'] or values['intra_affine_summary'] is not None or os.getenv('FLA_INTRACARD_CP', '0') != '0':
        raise RuntimeError('DHU capture requires a non-graph unsplit baseline: FLA_INTRACARD_CP=0')
    if values['cu_seqlens_cpu'] is None:
        raise RuntimeError('DHU packed capture requires existing CPU sequence metadata')
    state = {k: values[k] for k in ('w', 'do', 'dv', 'scale', 'cu_seqlens', 'cu_seqlens_cpu',
             'chunk_size', 'chunk_indices', 'chunk_offsets', 'state_v_first', 'dht')}
    state.update(q=values['qg'], k=values['kg'], gk=values['g'], h0=values['initial_state'])
    tail = {k: values[k] for k in ('q', 'k', 'v', 'v_new', 'g', 'beta', 'h', 'do', 'scale',
            'cu_seqlens', 'chunk_size', 'chunk_indices', 'state_v_first', 'dAqk', 'safe_gate',
            'use_gate_in_kernel', 'lower_bound')}
    tail['A'] = values['Akk']
    for key in ('g_org', 'A_log', 'dt_bias'):
        tail[key] = values.get(key)
    tensors = {id(v): v for mapping in (state, tail) for v in mapping.values() if isinstance(v, torch.Tensor)}
    size = sum(v.numel() * v.element_size() for v in tensors.values())
    budget = int(os.getenv('FLA_KDA_DHU_CAPTURE_MAX_GIB', '32')) * 2**30
    if size > budget:
        raise RuntimeError(f'DHU capture inputs require {size / 2**30:.2f} GiB; exceed capture budget')
    memo = {key: tensor.detach().to('cpu', copy=True) for key, tensor in tensors.items()}
    copy = lambda mapping: {k: memo[id(v)] if isinstance(v, torch.Tensor) else v for k, v in mapping.items()}
    payload = dict(format_version=1, state=copy(state), tail=copy(tail), metadata=dict(
        rank=rank, call=_seen, lengths=values['cu_seqlens_cpu'].diff().tolist(),
        environment={k: v for k, v in os.environ.items() if k.startswith('FLA_') or k == 'TRITON_F32_DEFAULT'},
        torch=str(torch.__version__), cp_present=values['cp_context'] is not None,
        scope='post-CP state scan and remaining backward; no CP communication timing'))
    path = Path(directory) / f'rank{rank}_pid{os.getpid()}_call{_seen}.pt'
    _saved += 1
    return payload, path, size, budget


def finish_capture(capture, gradients):
    if capture is None:
        return
    import torch

    payload, path, size, budget = capture
    size += sum(g.numel() * g.element_size() for g in gradients if g is not None)
    if size > budget:
        raise RuntimeError('DHU capture inputs plus gradients exceed capture budget')
    payload['expected_gradients'] = [g.detach().to('cpu', copy=True) if g is not None else None for g in gradients]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)
    print(f'KDA_DHU_CAPTURE_SAVED path={path} logical_gib={size / 2**30:.2f}', flush=True)
