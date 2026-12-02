"""Pinned-native AST checks; no torch/vLLM import or GPU access."""
from pathlib import Path
from types import SimpleNamespace as S
import ast,hashlib,json,sys
P=Path(__file__).resolve().parent
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')

def extract(path,cls,name,namespace):
 t=ast.parse(path.read_text());body=t.body
 if cls:body=next(n for n in body if isinstance(n,ast.ClassDef) and n.name==cls).body
 node=next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==name)
 node.decorator_list=[]
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
 return namespace[name]

def main():
 assert 'torch' not in sys.modules
 ns={'current_platform':S(is_cuda=lambda:True,is_device_capability_family=lambda x:x==120),'has_deep_gemm':lambda:True}
 native=extract(SITE/'v1/attention/backends/mla/indexer.py',None,'_supports_native_decode',ns)
 assert native(1) and native(2) and not native(3)
 path=SITE/'v1/worker/gpu/spec_decode/dspark/config.py'
 resolve=extract(path,'DSparkSpeculatorConfig','resolve_num_speculative_tokens',{'SpeculativeConfig':object})
 for k in (1,2,4):
  spec=S(num_speculative_tokens=k,draft_model_config=S(hf_config=S(dspark_block_size=5)))
  resolve(S,spec);assert spec.num_speculative_tokens==k
 graph=extract(SITE/'v1/worker/gpu/spec_decode/dflash/speculator.py','DFlashSpeculator','_num_graph_context_tokens',{})
 assert [graph(S(num_speculative_steps=1,max_num_tokens=8576),n) for n in (1,16,32)]==[2,32,64]
 src=(SITE/'models/deepseek_v4/nvidia/dspark.py').read_text()
 assert 'getattr(config, "n_mtp_layers", None) or 3' in src
 assert 'range(self.num_dspark_layers)' in src
 helper=P.parent/'balanced_k4_20261115/context_workspace.py'
 t=ast.parse(helper.read_text());f=next(n for n in t.body if isinstance(n,ast.FunctionDef))
 assert 'speculative' not in ast.unparse(f) and 'dspark' not in ast.unparse(f)
 j=json.loads((P/'candidate-k1.json').read_text());a=j['argv'];env=j['environment']
 spec=json.loads(a[a.index('--speculative-config')+1]);assert spec=={'method':'dspark','num_speculative_tokens':1,'draft_sample_method':'greedy','disable_eagle_block_drop':False}
 assert '--scheduler-cls' not in a
 graphcfg=json.loads(a[a.index('--compilation-config')+1]);assert graphcfg['max_decode_cudagraph_capture_tokens']==64
 assert graphcfg['decode_cudagraph_capture_request_sizes']==list(range(1,33))
 assert env['TASK3_ALLOW_UNSUPPORTED_DBO_SPEC']=='1'
 rows=set(map(int,env['TASK3_PACKED_FP8_FUSED_ROWS'].split(',')))
 assert rows==set(range(4,257,4))
 src=(P/'extension.py').read_text();tree=ast.parse(src);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
 assert ast.unparse(cls.bases[0])=='Task3PacketFullTileStreamsWorkerExtension'
 assert "spec.num_speculative_tokens!=1" in src and "draft.num_query_per_req!=1" in src
 for unwanted in ('c64_nospec','c64_dspark_context','structural_combo_20261114','ragged_pipeline_20261114','install_draft_context_kv_only'):
  assert unwanted not in src
 assert 'torch' not in sys.modules
 result=dict(passed=True,torch_imported=False,cuda_initialized=False,native_q2_supported=True,
  explicit_K1_not_overwritten=True,three_draft_layers_independent_of_K=True,native_context_workspace_K_agnostic=True,
  target_q2_graph_rows=[2,32,64],draft_q1_graph_rows=[1,16,32],packet_rows=sorted(rows),
  actual_CLI_roundtrip=False,GPU_or_model_invoked=False,native_q2_graph_GPU_qualified=False,
  files={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in P.iterdir() if x.is_file()},
  native_sources={str(x.relative_to(SITE)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [SITE/'v1/attention/backends/mla/indexer.py',path,SITE/'v1/worker/gpu/spec_decode/dflash/speculator.py',SITE/'models/deepseek_v4/nvidia/dspark.py']})
 with (P/'cpu-evidence-001.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
