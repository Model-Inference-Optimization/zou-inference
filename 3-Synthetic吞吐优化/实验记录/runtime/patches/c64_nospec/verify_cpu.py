"""Read-only source/shape qualification; never imports torch/vLLM."""
from pathlib import Path
from types import SimpleNamespace as S
import ast,hashlib,json
P=Path(__file__).resolve().parent
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')

def verify():
 source=(P/'extension.py').read_text();tree=ast.parse(source)
 cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
 assert ast.unparse(cls.bases[0])=='Task3PacketFullTileStreamsWorkerExtension'
 forbidden=['balanced_k4_packet_20261115','balanced_k4_20261115.overlay','structural_combo_20261114','ragged_pipeline_20261114','dspark_context_reuse','install_draft_context_kv_only','mhc_aux_fusion']
 assert all(t not in source for t in forbidden)
 assert 'v.speculative_config is not None' in source
 # Execute only actual simple native support predicate with inert capabilities.
 f=SITE/'v1/attention/backends/mla/indexer.py';t=ast.parse(f.read_text())
 node=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='_supports_native_decode')
 ns={'current_platform':S(is_cuda=lambda:True,is_device_capability_family=lambda x:x==120),'has_deep_gemm':lambda:True}
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(f),'exec'),ns)
 assert [ns['_supports_native_decode'](i) for i in (1,2,3,5)]==[True,True,False,False]
 # Actual original packet row parser has no K4/query dependency.
 f=P.parent/'packed_fp8_transport_research/fused/worker_bootstrap.py';t=ast.parse(f.read_text())
 node=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='selected_rows');ns={}
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(f),'exec'),ns)
 rows=ns['selected_rows'](','.join(str(4*x) for x in range(1,33)))
 assert rows==frozenset(range(4,129,4))
 config=json.loads((P/'candidate-k0.json').read_text());args=config['argv'];env=config['environment']
 assert '--speculative-config' not in args and '--scheduler-cls' not in args
 assert env['TASK3_SPEC_TOKENS']=='0' and env['TASK3_PHASE_COORD']=='0'
 assert env['TASK3_WORKER_EXTENSION_CLS']=='c64_nospec.extension.NoSpecWorkerExtension'
 j=json.loads(args[args.index('--compilation-config')+1]);assert j['max_decode_cudagraph_capture_tokens']==32
 assert j['decode_cudagraph_capture_request_sizes']==list(range(1,33))
 return dict(passed=True,torch_imported=False,cuda_initialized=False,native_next_n1=True,native_next_n2=True,
             native_next_n3=False,native_next_n5=False,packet_global_rows=sorted(rows),
             extension_inherits_k4=False,native_q1_graph_gpu_qualified=False,
             full_model_quality_established=False,
             files={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in P.iterdir() if x.is_file()},
             scope='CPU source/shape admission; no runtime install or model calls')
if __name__=='__main__':
 r=verify()
 with (P/'cpu-evidence-001.json').open('x') as f:json.dump(r,f,indent=2)
 print(json.dumps(r,indent=2))
