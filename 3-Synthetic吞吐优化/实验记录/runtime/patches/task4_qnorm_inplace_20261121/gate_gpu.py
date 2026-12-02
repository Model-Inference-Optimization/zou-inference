import os,sys,json,math,time,hashlib,datetime,gc
from pathlib import Path
import torch
ROOT=Path("/home/zoujiarui/aiinfra/task4")
sys.path.insert(0,str(ROOT/"runtime/patches"))
from task4_qnorm_inplace_20261121.integration import apply
from workspace_reuse_20261114.verify_qnorm_candidate import phase_cache

def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="4"
    import vllm._custom_ops
    torch.cuda.set_device(0);torch.manual_seed(20261121)
    native=torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    phase=phase_cache(327680,"cuda");cases=[]
    for n in [1,128,160,1137,4220,4288,8056,8192,8576]:
        q=torch.randn(n,64,512,dtype=torch.bfloat16,device="cuda");kv=torch.randn(n,512,dtype=q.dtype,device=q.device);kv_before=kv.clone()
        positions=(torch.arange(n,device="cuda",dtype=torch.int64)*31+259900)%327680
        slots=torch.arange(max(0,n-3),device="cuda",dtype=torch.int64);slots[::17]=-1
        cache=torch.full(((n+255)//256+1,256*584),90,dtype=torch.uint8,device="cuda");c1=cache.clone();c2=cache.clone()
        ref=native(q,kv,c1,slots,positions,phase,64,1e-6,256)
        work=q.clone();ptr=work.data_ptr();result=apply(work,kv,c2,slots,positions,phase,1e-6,256)
        torch.cuda.synchronize();torch.testing.assert_close(result,ref,atol=0.015625,rtol=0.0078125)
        assert result.data_ptr()==ptr and torch.equal(c1,c2) and torch.equal(kv,kv_before)
        cases.append(dict(rows=n,max_abs=float((result.float()-ref.float()).abs().max()),kv_bitwise_equal=True,output_aliases_input=True,kv_unmodified=True,eliminated_bytes=n*64*512*2))
        print(json.dumps(cases[-1]),flush=True)
        del q,kv,kv_before,positions,slots,cache,c1,c2,ref,work,result;gc.collect()
    # Distinct DBO streams operate on disjoint temporary projections and caches.
    streams=[torch.cuda.Stream(),torch.cuda.Stream()];pending=[]
    for stream in streams:
        with torch.cuda.stream(stream):
            q=torch.randn(128,64,512,device="cuda",dtype=torch.bfloat16);kv=torch.randn(128,512,device="cuda",dtype=q.dtype);pos=torch.arange(128,device="cuda",dtype=torch.int64)+260000;slots=torch.arange(128,device="cuda",dtype=torch.int64)
            cache=torch.zeros(2,256*584,device="cuda",dtype=torch.uint8);copy=cache.clone();ref=native(q,kv,copy,slots,pos,phase,64,1e-6,256);work=q.clone();apply(work,kv,cache,slots,pos,phase,1e-6,256);pending.append((work,ref,cache,copy))
    torch.cuda.synchronize()
    for work,ref,c1,c2 in pending:torch.testing.assert_close(work,ref,atol=0.015625,rtol=0.0078125);assert torch.equal(c1,c2)
    # Check allocation delta after both implementations have compiled/warmed.
    q=torch.randn(8576,64,512,device="cuda",dtype=torch.bfloat16);kv=torch.randn(8576,512,device="cuda",dtype=q.dtype);pos=torch.arange(8576,device="cuda",dtype=torch.int64);slots=torch.arange(8576,device="cuda",dtype=torch.int64);cache=torch.zeros(35,256*584,device="cuda",dtype=torch.uint8)
    torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();out=native(q,kv,cache,slots,pos,phase,64,1e-6,256);torch.cuda.synchronize();native_extra=torch.cuda.max_memory_allocated()-before;del out
    torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();apply(q,kv,cache,slots,pos,phase,1e-6,256);torch.cuda.synchronize();inplace_extra=torch.cuda.max_memory_allocated()-before
    assert native_extra>=8576*64*512*2 and inplace_extra<native_extra//4
    # Exercise the installed wrapper's CUDA graph fallback with valid model metadata.
    from types import SimpleNamespace
    from task4_qnorm_inplace_20261121.integration import install,status
    from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import DeepseekV4FlashInferSM120Attention as Cls
    install();fake=SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=cache,prefix="test"),padded_heads=64,eps=1e-6,rotary_emb=SimpleNamespace(cos_sin_cache=phase))
    meta={"test":SimpleNamespace(slot_mapping=slots,block_size=256)}
    # Eager mock exercises actual selected wrapper and increments calls.
    q=torch.randn_like(q);got=Cls._fused_qnorm_rope_kv_insert(fake,q.clone(),kv,pos,meta);torch.cuda.synchronize();assert status()["calls"]==1
    before_calls=status()["calls"];graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):got=Cls._fused_qnorm_rope_kv_insert(fake,q,kv,pos,meta)
    assert status()["calls"]==before_calls
    for seed in [1,2,3]:
        q.normal_();graph.replay();expected=native(q,kv,cache,slots,pos,phase,64,1e-6,256);torch.cuda.synchronize();torch.testing.assert_close(got,expected,atol=0,rtol=0)
    result=dict(passed=True,physical_gpu=4,cases=cases,cross_stream_isolated=True,graph_bypass_changed_inputs=True,native_extra_bytes=native_extra,inplace_extra_bytes=inplace_extra,source_sha256=hashlib.sha256((Path(__file__).parent/"integration.py").read_bytes()).hexdigest(),full_model_qualified=False,formal_performance_claim=None)
    out=Path(sys.argv[1]);out.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)
if __name__=="__main__":main()
