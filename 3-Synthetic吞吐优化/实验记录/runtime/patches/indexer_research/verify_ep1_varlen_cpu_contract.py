"""CPU contract for the EP4 local-attention varlen profile, no torch/vLLM import."""
from __future__ import annotations
import ast
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import sm120_varlen_overlay_core as core
import sm120_varlen_b12x_ep1_k3_nightly_be47189f3 as ep1
from sm120_varlen_b12x_ep0_k3 import plan_k3_rows, zero_query_shape

# Retain every EP0 regression and execute its zero-query buffer implementation.
with contextlib.redirect_stdout(io.StringIO()) as previous_output:
    import verify_varlen_overlay_cpu_contract as ep0
config = copy.deepcopy(ep0.config)
config.parallel_config.enable_expert_parallel = True
config.parallel_config.pipeline_parallel_size = 1
config.parallel_config.all2all_backend = "allgather_reducescatter"
config.parallel_config.enable_dbo = False
config.lora_config = None
assert ep1.eligible_config(config)
assert config.parallel_config.enable_expert_parallel is True
assert not core.eligible_config(config)
assert not ep1.eligible_config(ep0.config)
rejects = [
    ("parallel_config", "enable_expert_parallel", False),
    ("parallel_config", "data_parallel_size", 2),
    ("parallel_config", "tensor_parallel_size", 4),
    ("parallel_config", "pipeline_parallel_size", 2),
    ("parallel_config", "all2all_backend", "deepep_high_throughput"),
    ("parallel_config", "decode_context_parallel_size", 2),
    ("parallel_config", "prefill_context_parallel_size", 2),
    ("parallel_config", "enable_eplb", True),
    ("parallel_config", "enable_dbo", True),
    ("speculative_config", "enable_adaptive_verification", True),
    ("speculative_config", "num_speculative_tokens", 5),
    ("speculative_config", "method", "mtp"),
    ("attention_config", "indexer_kv_dtype", "mxfp4"),
    ("kernel_config", "moe_backend", "cutlass"),
]
for parent, key, value in rejects:
    candidate = copy.deepcopy(config)
    setattr(getattr(candidate, parent), key, value)
    assert not ep1.eligible_config(candidate), (parent, key, value)
candidate = copy.deepcopy(config)
candidate.lora_config = NS()
assert not ep1.eligible_config(candidate)
for rank in range(4):
    groups = ep1.validate_runtime_groups(NS(world_size=1), NS(world_size=4,rank_in_group=rank), NS(world_size=4,rank_in_group=rank))
    assert groups["dp_rank"] == groups["ep_rank"] == rank
for tp, dp, ep in [
    (NS(world_size=4), NS(world_size=4,rank_in_group=0), NS(world_size=4,rank_in_group=0)),
    (NS(world_size=1), NS(world_size=2,rank_in_group=0), NS(world_size=4,rank_in_group=0)),
    (NS(world_size=1), NS(world_size=4,rank_in_group=0), NS(world_size=8,rank_in_group=0)),
    (NS(world_size=1), NS(world_size=4,rank_in_group=1), NS(world_size=4,rank_in_group=0)),
]:
    try:
        ep1.validate_runtime_groups(tp, dp, ep)
    except RuntimeError:
        pass
    else:
        raise AssertionError("unqualified runtime groups accepted")

# Query owner IDs remain DP-rank-local, including an idle rank. They must not
# become EP expert IDs or all-gather offsets. Check actual pairing contract.
partitions = [
    ([4]*32, [131072]*32),
    ([1,3,4], [131072,129000,132000]),
    ([0,0,0], [0,0,0]),
    ([4,2,1,3], [132000,130000,127000,128000]),
]
rank_rows = []
builders = []
for rank, (qlens, ends) in enumerate(partitions):
    if sum(qlens):
        plan = plan_k3_rows(qlens, ends)
        assert plan["real_rows"] == sum(qlens)
        for atom in plan["atoms"]:
            rows = plan["rows"][atom["start"]:atom["start"]+atom["width"]]
            assert len({row["owner"] for row in rows}) == 1
        assert all(0 <= row["owner"] < len(qlens) for row in plan["rows"][:sum(qlens)])
    else:
        assert zero_query_shape(len(qlens), 128)["indices"] == [len(qlens)]
    b = ep0.cls()
    b.supports_varlen = True
    b.vllm_config = config
    b.decode_seq_lens_buffer = ep0.Buffer([99]*128)
    b.expanded_block_table_buffer = ep0.Buffer([[99]*4 for _ in range(128)])
    b.decode_lens_buffer = ep0.Buffer([99]*128)
    b.decode_indices_buffer = ep0.Buffer([99]*128)
    b.per_req_decode_lens_buffer = ep0.Buffer([99]*128)
    builders.append(b)
    rank_rows.append({"rank":rank,"local_queries":sum(qlens),"local_requests":len(qlens)})

patched = core.compile_patched_build(ep0.fixture, ep0.cls.build, "<ep1-zero-query-contract>")
wrapped = ep1.make_build_wrapper(ep0.cls.build, patched, lambda: True)
zero = wrapped(builders[2], 0, NS(num_decodes=3,num_decode_tokens=0))
assert zero == dict(seq_lens=[0],block_table=[[0]*4],decode_lens=[1],indices=[3],per_req=[0,0,0],padding=False,public_tokens=0)
assert all(b.decode_seq_lens_buffer.data == [99]*128 for i,b in enumerate(builders) if i != 2)
for rank in (0,1,3):
    assert wrapped(builders[rank],0,NS(num_decodes=len(partitions[rank][0]),num_decode_tokens=sum(partitions[rank][0])))[0] == "nonempty"
# The EP0 path remains unpatched by the EP1 wrapper.
other = copy.copy(builders[0])
other.vllm_config = ep0.config
other.supports_varlen = False
assert wrapped(other,0,NS(num_decodes=3,num_decode_tokens=0)) == ("stock",0,False)

root = Path(__file__).resolve().parents[2] / "venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"
hashes = core.verify_sources(root, ep1.EXPECTED_SOURCES)
boundary = ep1.source_boundary_evidence(root, config)
tree = core.patched_build_ast((root/core.INDEXER).read_text())
compile(tree,"<ep1-real-build-ast>","exec")
assert "torch" not in sys.modules and "vllm" not in sys.modules
result = {
    "passed":True, "profile":ep1.PROFILE,
    "EP0_regression_preserved":True, "config_rejections":len(rejects)+1,
    "runtime_rank_partitions_checked":4, "runtime_group_rejections":4,
    "rank_local_queries":rank_rows, "idle_rank_persistent_dummy_executed":True,
    "other_rank_buffers_unchanged":True, "real_build_AST_compiled":True,
    "source_files":len(hashes), "source_sha256":hashes,
    "boundary":boundary, "torch_or_vllm_imported":False,
    "gpu_correctness_validated":False,
    "profile_sha256":hashlib.sha256(Path(ep1.__file__).read_bytes()).hexdigest(),
}
print(json.dumps(result,indent=2))
