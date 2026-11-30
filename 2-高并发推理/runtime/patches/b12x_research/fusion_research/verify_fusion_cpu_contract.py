"""CPU source/ABI contract; does not initialize CUDA."""
from pathlib import Path
import ast
import json
import sys
import hashlib
import random
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import torch
import fusion_entry
manifest=fusion_entry.verify_sources()
fusion_entry.install_dispatch()
schema=torch.ops.task3_b12x.tp_moe_dynamic_mapped_launch.default._schema
assert len(schema.arguments)==64
mapping_arg=[x for x in schema.arguments if x.name=="task3_expert_map"]
assert len(mapping_arg)==1 and mapping_arg[0].alias_info is None
dynamic=ast.parse((ROOT/"task3_dynamic_mapped.py").read_text())
mapped_calls=[n for n in ast.walk(dynamic) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="_task3_mapped_route_id"]
assert len(mapped_calls)==8
impl=ast.parse((ROOT/"task3_fusion_impl.py").read_text())
assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="remap_routes_into" for n in ast.walk(impl))
for file in ROOT.glob("*.py"):ast.parse(file.read_text())
rng=random.Random(73)
for layout in ("linear","round_robin"):
    E,L=256,64
    shards=[list(range(rank*L,(rank+1)*L)) if layout=="linear" else list(range(rank,E,4)) for rank in range(4)]
    maps=[[-1]*E for _ in range(4)]
    for rank,owned in enumerate(shards):
        for lid,gid in enumerate(owned):maps[rank][gid]=lid
    for gid in [-999,-1,E,E+100]+[rng.randrange(E) for _ in range(500)]:
        mapped=[part[gid] if 0<=gid<E else -1 for part in maps]
        assert sum(x>=0 for x in mapped)==int(0<=gid<E)
        if 0<=gid<E:
            rank=next(i for i,lid in enumerate(mapped) if lid>=0)
            assert shards[rank][mapped[rank]]==gid
assert not torch.cuda.is_initialized()
report={"status":"cpu_contract_passed","gpu_initialized":False,"cuda_compilation":"not_executed",
        "custom_op_arguments":len(schema.arguments),"map_argument_read_only":True,"route_reads_fused":len(mapped_calls),
        "generated_sha256":manifest["output_sha256"],
        "entry_sha256":hashlib.sha256((ROOT/"fusion_entry.py").read_bytes()).hexdigest()}
(ROOT/"cpu-contract.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
