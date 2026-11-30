"""CPU-only route ownership/reduction contract; does not import CUDA packages."""
from __future__ import annotations
import ast
from pathlib import Path

def remap(ids, weights, mapping, local_e):
    out_ids, out_weights = [], []
    for gid, weight in zip(ids, weights):
        lid = mapping[gid] if 0 <= gid < len(mapping) else -1
        valid = 0 <= lid < local_e
        out_ids.append(lid if valid else -1)
        out_weights.append(weight if valid else 0.0)
    return out_ids, out_weights

def check():
    global_e, ranks, local_e = 256, 4, 64
    for placement in ("linear", "round_robin"):
        maps = []
        for rank in range(ranks):
            mapping = [-1] * global_e
            owned = range(rank*local_e, (rank+1)*local_e) if placement == "linear" else range(rank,global_e,ranks)
            for local, global_id in enumerate(owned):
                mapping[global_id] = local
            maps.append(mapping)
        # Invalid sentinels, first/last expert, uneven per-token ownership, 0 weights.
        ids = [-1, 0, 1, 63, 64, 65, 127, 128, 191, 192, 254, 255, 256, 2**40]
        weights = [0.25 + i / 31 for i in range(len(ids))]
        weights[5] = 0
        expected = sum((gid+1) * w for gid,w in zip(ids,weights) if 0 <= gid < global_e)
        actual = 0
        valid_route_total = 0
        for mapping in maps:
            local_ids, local_weights = remap(ids,weights,mapping,local_e)
            inv = {local:gid for gid,local in enumerate(mapping) if local >= 0}
            valid_route_total += sum(local >= 0 for local in local_ids)
            actual += sum((inv[local]+1)*w for local,w in zip(local_ids,local_weights) if local >= 0)
            assert all(w == 0 for local,w in zip(local_ids,local_weights) if local < 0)
        assert abs(actual-expected) < 1e-10
        assert valid_route_total == sum(0 <= gid < global_e for gid in ids)
        # A token whose routes all belong elsewhere produces an exact zero partial.
        remote_ids = [gid for gid,local in enumerate(maps[0]) if local < 0][:8]
        local_ids, local_weights = remap(remote_ids,[1/8]*8,maps[0],local_e)
        assert local_ids == [-1]*8 and local_weights == [0]*8
    for file in Path(__file__).parent.glob("*.py"):
        ast.parse(file.read_text(), filename=str(file))
    print("PASS: linear and round-robin maps, exact route partition, original weights, invalid sentinels, zero-local partial, Python syntax")
    print("GPU numerical equivalence and CUDA graph replay remain REQUIRED before serving.")

if __name__ == "__main__":
    check()
