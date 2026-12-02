"""Guarded inactive native in-place Qnorm overlay; CPU review only until GPU gates."""
import functools,hashlib,importlib.util,json,math,os,pathlib,sys
ROOT=pathlib.Path(__file__).parent;PROJECT=ROOT.parents[2];BASE=ROOT.parent/"task4_qnorm_native_out_research";INT32_MAX=(1<<31)-1
_STATE={"active":False,"calls":0,"fallbacks":0,"eliminated_output_bytes":0};_BASE=None
def verify():
 manifest=json.loads((ROOT/"manifest.json").read_text())
 for path,expected in manifest["sources"].items():
  if hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()!=expected:raise RuntimeError("Native guarded source drift")
 return manifest
def engine():
 global _BASE
 if _BASE is None:
  verify();spec=importlib.util.spec_from_file_location("_task4_native_guarded_engine",BASE/"integration.py");module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.verify();_BASE=module
 return _BASE
def metadata_guard(q,kv,cache,slots,positions,phase,eps,block_size):
 import torch
 tensors=[q,kv,cache,slots,positions,phase]
 if len({x.device for x in tensors})!=1 or q.device.type!="cuda":raise ValueError("All inputs must use one CUDAdevice")
 if q.dtype!=torch.bfloat16 or q.ndim!=3 or tuple(q.shape[1:])!=(64,512):raise ValueError("Expected BF16 Q[N,64,512]")
 if kv.dtype!=q.dtype or kv.shape!=(q.shape[0],512):raise ValueError("Expected BF16 KV[N,512]")
 if positions.dtype!=torch.int64 or positions.shape!=(q.shape[0],):raise ValueError("Position ABI mismatch")
 if slots.dtype!=torch.int64 or slots.ndim!=1 or slots.numel()>q.shape[0]:raise ValueError("Slot ABI mismatch")
 if phase.dtype!=torch.float32 or phase.ndim!=2 or phase.shape[1]!=64 or phase.shape[0]<=0:raise ValueError("Phase ABI mismatch")
 if isinstance(block_size,bool) or not isinstance(block_size,int) or block_size<=0 or block_size>INT32_MAX:raise ValueError("Blocksize ABI mismatch")
 if isinstance(eps,bool) or not isinstance(eps,(float,int)) or not math.isfinite(eps) or eps<=0:raise ValueError("Invalid RMS epsilon")
 if cache.dtype!=torch.uint8 or cache.ndim!=2 or cache.shape[0]<=0 or cache.shape[1]!=block_size*584:raise ValueError("Expected native packed cache blockbytes")
 if any(not x.is_contiguous() for x in tensors):raise ValueError("All input ABIstrides must be contiguous")
 if q.shape[0]>INT32_MAX or cache.stride(0)>INT32_MAX:raise ValueError("Native signed32 ABI overflow")
 # 128-bit vector loads/stores require aligned Q/KV/phase/cache pointers.
 for tensor in [q,kv,cache,phase]:
  if tensor.numel() and tensor.data_ptr()%16:raise ValueError("Native vector ABI requires16bytealignment")
 nonempty=[x for x in tensors if x.numel()]
 if len({x.untyped_storage().data_ptr() for x in nonempty})!=len(nonempty):raise ValueError("Input/output storage alias, including slotmapping")
 return True

def apply(q,kv,cache,slots,positions,phase,eps,block_size):
 import torch
 if torch.compiler.is_compiling():raise RuntimeError("Direct native API eageronly")
 metadata_guard(q,kv,cache,slots,positions,phase,eps,block_size)
 # Device must be selected before capture/stream checks. No GPU values are read
 # or synchronized: ranges remain engine-owned invariants and are GPU-gated.
 with torch.cuda.device(q.device):
  if torch.cuda.is_current_stream_capturing():raise RuntimeError("Direct native API eageronly")
  if torch.cuda.get_device_capability(q.device)!=(12,0):raise ValueError("Only compiled SM120 is qualified")
  if not q.shape[0]:return q
  return engine().apply(q,kv,cache,slots,positions,phase,eps,block_size)

def require_gate(path):
 gate_path=pathlib.Path(path).resolve()
 if not gate_path.is_relative_to(PROJECT/"results") or not gate_path.is_file():raise RuntimeError("Source-matched GPUgate required")
 gate=json.loads(gate_path.read_text());required={(n,short) for n in [0,1,17,128,160,511,1023,1024,1137,4220,4288,8056,8192,8576] for short in [False,True]}
 cases=gate.get("cases",[])
 if gate.get("passed") is not True or gate.get("GPU_executed") is not True or len(cases)!=28 or {(c.get("rows"),c.get("short_slots")) for c in cases}!=required:raise RuntimeError("Incomplete numeric GPUcase matrix")
 if not all(c.get("Q_bitwise_equal") is True and c.get("KV_bitwise_equal") is True and c.get("output_alias") is True for c in cases):raise RuntimeError("Rejected GPUcase")
 for key in ["integration.py","manifest.json"]:
  if gate.get("plan",{}).get("sources",{}).get(str(ROOT/key))!=hashlib.sha256((ROOT/key).read_bytes()).hexdigest():raise RuntimeError("Guarded GPUgate source differs")
 for path,expected in verify()["sources"].items():
  if gate.get("plan",{}).get("sources",{}).get(path)!=expected:raise RuntimeError("Dependency GPUgate source differs")
 detail_path=pathlib.Path(gate.get("stream_graph_allocation","")).resolve()
 if detail_path.parent!=gate_path.parent or not detail_path.is_file() or hashlib.sha256(detail_path.read_bytes()).hexdigest()!=gate.get("stream_graph_allocation_sha256"):raise RuntimeError("Stream/graph/allocation evidence differs")
 detail=json.loads(detail_path.read_text())
 if not all(detail.get(k) is True for k in ["passed","cross_stream_isolated","graph_bypass_changed_inputs"]) or detail.get("inplace_extra_bytes")!=0 or detail.get("native_extra_bytes",0)<8576*64*512*2:raise RuntimeError("Stream/graph/allocation proof incomplete")
 return gate

def install(*,operator_probe=False):
 if os.environ.get("TASK4_NATIVE_QNORM_GUARDED_INSTALL")!="1":raise RuntimeError("Inactive guardedresearch; explicitqualificationoptinrequired")
 import torch
 from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import DeepseekV4FlashInferSM120Attention as cls
 if _STATE["active"] or hasattr(cls,"_task4_qnorm_inplace"):raise RuntimeError("Qnorm overlay already installed")
 verify()
 if not operator_probe:require_gate(os.environ.get("TASK4_NATIVE_QNORM_GUARDED_GATE",""))
 original=cls._fused_qnorm_rope_kv_insert
 @functools.wraps(original)
 def wrapped(module,q,kv,positions,metadata):
  if torch.compiler.is_compiling():return original(module,q,kv,positions,metadata)
  with torch.cuda.device(q.device):
   if torch.cuda.is_current_stream_capturing():return original(module,q,kv,positions,metadata)
  item=metadata.get(module.swa_cache_layer.prefix) if isinstance(metadata,dict) else None;cache=module.swa_cache_layer.kv_cache
  if item is None or module.padded_heads!=64 or not cache.is_contiguous():
   _STATE["fallbacks"]+=1;return original(module,q,kv,positions,metadata)
  flat=cache.view(cache.shape[0],-1);phase=module.rotary_emb.cos_sin_cache
  try:metadata_guard(q,kv,flat,item.slot_mapping,positions,phase,module.eps,item.block_size)
  except ValueError:
   _STATE["fallbacks"]+=1;return original(module,q,kv,positions,metadata)
  # Do not catch failures after launch: invalid CUDAexecution must remain visible.
  result=apply(q,kv,flat,item.slot_mapping,positions,phase,module.eps,item.block_size)
  _STATE["calls"]+=1;_STATE["eliminated_output_bytes"]+=q.numel()*q.element_size();return result
 cls._fused_qnorm_rope_kv_insert=wrapped;cls._task4_qnorm_inplace=True
 _STATE.update(active=True,source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),generation=os.environ.get("TASK4_LAUNCH_GENERATION"));return dict(_STATE)
def status():return dict(_STATE)
