"""Explicit eager native in-place Qnorm candidate, not qualified for service use."""
import ctypes,functools,hashlib,json,os,pathlib
ROOT=pathlib.Path(__file__).parent
_STATE={"active":False,"calls":0,"fallbacks":0,"eliminated_output_bytes":0};_LIB=None
def verify():
 manifest=json.loads((ROOT/"manifest.json").read_text())
 for path,want in {**manifest["sources"],**manifest.get("caller_source_pins",{})}.items():
  if hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()!=want:raise RuntimeError("Native Qnorm source drift: "+path)
 library=ROOT/"build/libtask4_qnorm_native.so"
 if hashlib.sha256(library.read_bytes()).hexdigest()!=manifest["library_sha256"]:raise RuntimeError("Native Qnorm library drift")
 return manifest

def load():
 global _LIB
 if _LIB is None:
  verify();library=ctypes.CDLL(str(ROOT/"build/libtask4_qnorm_native.so"));fn=library.task4_qnorm_native_inplace
  fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p];fn.restype=ctypes.c_int;_LIB=library
 return _LIB

def apply(q,kv,cache,slots,positions,phase,eps,block_size):
 import torch
 if q.device.type!="cuda" or q.dtype!=torch.bfloat16 or q.ndim!=3 or tuple(q.shape[1:])!=(64,512) or not q.is_contiguous():raise ValueError("Expected BF16 contiguous CUDA Q[N,64,512]")
 if kv.dtype!=q.dtype or kv.shape!=(q.shape[0],512) or not kv.is_contiguous():raise ValueError("KV ABI mismatch")
 if cache.dtype!=torch.uint8 or cache.ndim!=2 or not cache.is_contiguous():raise ValueError("Cache ABI mismatch")
 if slots.dtype!=torch.int64 or slots.ndim!=1 or not slots.is_contiguous() or slots.numel()>q.shape[0]:raise ValueError("Slot ABI mismatch")
 if positions.dtype!=torch.int64 or positions.shape!=(q.shape[0],) or not positions.is_contiguous():raise ValueError("Position ABI mismatch")
 if phase.dtype!=torch.float32 or phase.ndim!=2 or phase.shape[1]!=64 or not phase.is_contiguous():raise ValueError("Phase ABI mismatch")
 if len({x.device for x in [q,kv,cache,slots,positions,phase]})!=1:raise ValueError("Mixed devices")
 if len({x.untyped_storage().data_ptr() for x in [q,kv,cache,positions,phase] if x.numel()})!=sum(bool(x.numel()) for x in [q,kv,cache,positions,phase]):raise ValueError("Unexpected input/output storage alias")
 if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():raise RuntimeError("Native direct API eager-only")
 if q.shape[0]==0:return q
 with torch.cuda.device(q.device):
  stream=torch.cuda.current_stream(q.device);rc=load().task4_qnorm_native_inplace(q.data_ptr(),kv.data_ptr(),cache.data_ptr(),slots.data_ptr(),positions.data_ptr(),phase.data_ptr(),q.shape[0],slots.numel(),int(block_size),cache.stride(0),float(eps),stream.cuda_stream)
 if rc:raise RuntimeError("Native Qnorm CUDA launch error code "+str(rc))
 return q

def install(*,operator_probe=False):
 if os.environ.get("TASK4_NATIVE_QNORM_RESEARCH_INSTALL")!="1":raise RuntimeError("Inactive research candidate: explicit fresh-worker qualification opt-in required")
 import torch
 from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import DeepseekV4FlashInferSM120Attention as cls
 if _STATE["active"] or hasattr(cls,"_task4_qnorm_inplace"):raise RuntimeError("Qnorm overlay already installed")
 manifest=verify()
 if not operator_probe:
  gate_path=pathlib.Path(os.environ.get("TASK4_NATIVE_QNORM_GATE","" )).resolve()
  if not gate_path.is_relative_to(ROOT.parents[2]/"results") or not gate_path.is_file():raise RuntimeError("Complete native Qnorm GPU evidence required")
  gate=json.loads(gate_path.read_text())
  if gate.get("passed") is not True or gate.get("GPU_executed") is not True:raise RuntimeError("Native Qnorm GPU gate did not pass")
  cases=gate.get("cases",[]);expected_cases={(n,b) for n in [0,1,17,128,160,511,1023,1024,1137,4220,4288,8056,8192,8576] for b in [False,True]}
  if len(cases)!=28 or {(x.get("rows"),x.get("short_slots")) for x in cases}!=expected_cases or not all(x.get("Q_bitwise_equal") is True and x.get("KV_bitwise_equal") is True and x.get("output_alias") is True for x in cases):raise RuntimeError("Native Qnorm numeric case matrix incomplete")
  detail_path=pathlib.Path(gate.get("stream_graph_allocation","")).resolve()
  if detail_path.parent!=gate_path.parent or not detail_path.is_file():raise RuntimeError("Missing native stream/graph/allocation proof")
  details=json.loads(detail_path.read_text())
  if not all(details.get(k) is True for k in ["passed","cross_stream_isolated","graph_bypass_changed_inputs"]):raise RuntimeError("Native Qnorm stream/graph proof incomplete")
  if details.get("inplace_extra_bytes")!=0 or details.get("native_extra_bytes",0)<8576*64*512*2:raise RuntimeError("Native Qnorm allocation proof incomplete")
  pins=gate.get("plan",{}).get("sources",{})
  for path in [ROOT/"integration.py",ROOT/"native_inplace.cu",ROOT/"manifest.json",ROOT/"build/libtask4_qnorm_native.so"]:
   if pins.get(str(path))!=hashlib.sha256(path.read_bytes()).hexdigest():raise RuntimeError("Native Qnorm GPU evidence source drift")
 load();original=cls._fused_qnorm_rope_kv_insert
 @functools.wraps(original)
 def wrapped(module,q,kv,positions,metadata):
  if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():return original(module,q,kv,positions,metadata)
  cache=module.swa_cache_layer.kv_cache;item=metadata.get(module.swa_cache_layer.prefix) if isinstance(metadata,dict) else None
  if item is None or cache.dtype!=torch.uint8 or q.dtype!=torch.bfloat16 or q.ndim!=3 or tuple(q.shape[1:])!=(64,512) or module.padded_heads!=64 or not q.is_contiguous() or not kv.is_contiguous() or not positions.is_contiguous() or not item.slot_mapping.is_contiguous():
   _STATE["fallbacks"]+=1;return original(module,q,kv,positions,metadata)
  result=apply(q,kv,cache.view(cache.shape[0],-1),item.slot_mapping,positions,module.rotary_emb.cos_sin_cache,module.eps,item.block_size)
  _STATE["calls"]+=1;_STATE["eliminated_output_bytes"]+=q.numel()*q.element_size();return result
 cls._fused_qnorm_rope_kv_insert=wrapped;cls._task4_qnorm_inplace=True
 _STATE.update(active=True,generation=os.environ.get("TASK4_LAUNCH_GENERATION"),source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),library_sha256=manifest["library_sha256"],GPU_gate_required=True)
 return dict(_STATE)
def status():return dict(_STATE)
