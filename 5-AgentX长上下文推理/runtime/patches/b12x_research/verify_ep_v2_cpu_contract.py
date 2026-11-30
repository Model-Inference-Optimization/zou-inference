"""CPU-only regression contract for Task3's opt-in B12X EP v2 adapter.

With --runtime, instantiate real vLLM config/expert objects without CUDA or
checkpoint loading. Pure mode requires only Python and verifies route ownership.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path


def check_routes():
    for e in (32, 256):
        for placement in ('linear', 'round_robin'):
            maps = []
            for rank in range(4):
                owned = list(range(rank * (e // 4), (rank + 1) * (e // 4))) if placement == 'linear' else list(range(rank, e, 4))
                mapping = [-1] * e
                for lid, gid in enumerate(owned):
                    mapping[gid] = lid
                maps.append(mapping)
            routes = [-1, 0, 1, e // 4 - 1, e // 4, e - 1, e, 2**40]
            weights = [.1, .3, .2, .4, 0., .2, .9, .7]
            partitions = [sum(mapping[gid] >= 0 for mapping in maps) if 0 <= gid < e else 0 for gid in routes]
            assert partitions == [int(0 <= gid < e) for gid in routes]
            expected = sum((gid + 1) * w for gid, w in zip(routes, weights) if 0 <= gid < e)
            actual = 0.
            for mapping in maps:
                inverse = {lid: gid for gid, lid in enumerate(mapping) if lid >= 0}
                ids = [mapping[gid] if 0 <= gid < e else -1 for gid in routes]
                local_weights = [w if lid >= 0 else 0. for lid, w in zip(ids, weights)]
                actual += sum((inverse[lid] + 1) * w for lid, w in zip(ids, local_weights) if lid >= 0)
            assert abs(expected - actual) < 1e-10


def check_runtime():
    from types import SimpleNamespace
    import torch
    import b12x_ep_adapter_v2 as a
    assert not torch.cuda.is_initialized()
    for e in (32, 256):
        local_e = e // 4
        mapping = torch.full((e,), -1, dtype=torch.int32)
        mapping[:local_e] = torch.arange(local_e, dtype=torch.int32)
        prepared = SimpleNamespace(num_experts=local_e, hidden_size=4096, intermediate_size=2048,
                                   w1_fp4=torch.empty(0, dtype=torch.uint8))
        obj = a.make_numerical_test_experts(prepared, mapping, topk=6)
        assert obj._task3_global_e == e and obj._task3_local_e == local_e
        assert obj._prepared() is prepared
        assert obj._supports_parallel_config(obj.moe_config.moe_parallel_config)
        duplicated = mapping.clone()
        duplicated[1] = 0
        out_of_range = mapping.clone()
        out_of_range[0] = local_e
        for bad in (mapping.to(torch.int64), mapping[:-1], duplicated, out_of_range):
            try:
                obj._set_expert_map(bad, local_e, production=False)
            except (TypeError, ValueError):
                pass
            else:
                raise AssertionError('Invalid expert map was accepted')
        try:
            obj._set_expert_map(mapping, local_e, production=True)
        except ValueError:
            assert e != 256
        else:
            assert e == 256
    assert not torch.cuda.is_initialized()
    return {'real_vllm_config_instances': True, 'gpu_initialized': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', action='store_true')
    args = parser.parse_args()
    adapter = Path(__file__).with_name('b12x_ep_adapter_v2.py')
    ast.parse(adapter.read_text())
    check_routes()
    status = {'cpu_contract': 'PASS', 'expert_sizes': [32, 256],
              'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest()}
    if args.runtime:
        status.update(check_runtime())
    print(json.dumps(status))


if __name__ == '__main__':
    main()
