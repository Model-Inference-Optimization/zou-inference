"""Prepare clean nativeEPdet K5 numerical config; never launch or mount."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path('/home/zoujiarui/aiinfra/task4');W=ROOT/'work/agentx-c64-gpu0123-20261130';VENV=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3');PACKAGE=W/'ep-deterministic-regquant-v1';MODEL='/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'


def make_config(run,fc1_gate=None):
    if not re.fullmatch('agentx-2000-epdet-[A-Za-z0-9_-]+',run):raise ValueError('Fresh EP diagnostic run id')
    out=ROOT/'results'/run;manifest=Path(__file__).parent/'manifest.json'
    comp=dict(cudagraph_mode='FULL_DECODE_ONLY',prefill_cudagraph_capture_token_sizes=[],decode_cudagraph_capture_request_sizes=list(range(1,33)),max_decode_cudagraph_capture_requests=32,max_decode_cudagraph_capture_tokens=192)
    spec=dict(method='dspark',num_speculative_tokens=5,draft_sample_method='greedy',disable_eagle_block_drop=False)
    argv=[str(VENV/'bin/python'),str(VENV/'bin/vllm'),'serve',MODEL]
    values={'--host':'127.0.0.1','--port':'18121','--served-model-name':'deepseek-v4-flash','--distributed-executor-backend':'mp','--tensor-parallel-size':'1','--data-parallel-size':'4','--pipeline-parallel-size':'1','--kv-cache-dtype':'fp8','--block-size':'256','--max-model-len':'327680','--max-num-seqs':'32','--max-num-batched-tokens':'8576','--gpu-memory-utilization':'0.86','--attention_config.indexer_kv_dtype':'fp8','--attention-backend':'FLASHINFER_MLA_SPARSE_DSV4','--moe-backend':'b12x','--api-server-count':'1','--worker-extension-cls':'epdiag.worker.DeterministicEPProbeWorker','--compilation-config':json.dumps(comp),'--speculative-config':json.dumps(spec),'--kv-offloading-backend':'native','--kv-offloading-size':'96','--sse-keep-alive-interval':'10','--cache-aware-admission-window':'32','--prefix-cache-retention-interval':'4096','--long-prefill-token-threshold':'4096'}
    for key,val in values.items():argv.extend([key,val])
    argv+=['--trust-remote-code','--enable-prefix-caching','--enable-chunked-prefill','--enable-prompt-tokens-details','--disable-uvicorn-access-log','--no-enable-flashinfer-autotune','--enable-cumem-allocator','--enable-extensible-kv-cache','--enable-expert-parallel']
    cache=ROOT/'runtime/cache'
    env=dict(HOME='/home/zoujiarui',USER='zoujiarui',LOGNAME='zoujiarui',PATH=str(VENV/'bin')+':/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',LANG='C.UTF-8',LC_ALL='C.UTF-8',CUDA_VISIBLE_DEVICES='0,1,2,3',PYTHONPATH=str(PACKAGE),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',TASK4_RUNTIME='1',TASK4_EP_DIAG='1',TASK4_EP_DIAG_REGQUANT='1',TASK4_EP_DIAG_PACKAGE_SHA256=sha256(manifest.read_bytes()).hexdigest(),TASK4_TARGET_PROBE='1',TASK4_INDEXER_CALL_CAP='1',TASK4_TRANSIENT_RESERVE_GIB='2',TASK4_LAUNCH_GENERATION=run,TASK4_WORKLOAD_SNAPSHOT_ROOT=str(out/'workload-snapshots'),VLLM_USE_V2_MODEL_RUNNER='1',VLLM_SPARSE_INDEXER_MAX_LOGITS_MB='512',VLLM_USE_SIMPLE_KV_OFFLOAD='0',VLLM_KV_CACHE_LAYOUT='BLHNC',VLLM_ENGINE_READY_TIMEOUT_S='1800',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_SERVER_DEV_MODE='1',CUDA_MODULE_LOADING='EAGER',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',B12X_DYNAMIC_DETERMINISTIC_OUTPUT='1',B12X_W4A8_TINY_DECODE='0',NCCL_MIN_NCHANNELS='16',NCCL_MAX_NCHANNELS='16',NCCL_PROTO='Simple')
    for key,name in [('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg'),('TRITON_CACHE_DIR','triton'),('TORCH_EXTENSIONS_DIR','torch_extensions'),('CUDA_CACHE_PATH','cuda'),('VLLM_CACHE_ROOT','vllm'),('FLASHINFER_WORKSPACE_BASE','flashinfer')]:env[key]=str(cache/name)
    if fc1_gate is not None:
        gate=Path(fc1_gate).resolve()
        if not gate.is_relative_to(ROOT/'results'):raise ValueError('OwnFC1det gate path only')
        env['TASK4_EP_DIAG_FC1_GATE']=str(gate)
    env['CPATH']=str(ROOT/'runtime/builddeps/python-headers/usr/include/python3.12')+':'+str(ROOT/'runtime/builddeps/python-headers/usr/include')
    return dict(id=run,argv=argv,environment=env,cwd=str(ROOT),log=str(out/'service.log'),gpu_ids=[0,1,2,3],provenance=dict(formal_eligible=False,status='CPUcandidate only; nativeEP deterministic diagnostic',explicit_differences=['custompacket/fusedmap/ownership/FP8dispatch disabled','nativegroupedM128 alltails','nativeFC1fallback allowed','noDBO','nativeCPUoffload noSharedFS','memoryutil0.86 forfullroutebuffer','attentionworkspace512MiB sameasprior320Kprofile'],numerical_limits=dict(relative_l2_max=.03,cosine_min=.999),source_pins={'vllm.v1.attention.backends.mla.indexer':'143db09911bc6761a8eed27a81c8b222b0a6aca348ebd292da15f37e459f93fe','vllm.model_executor.layers.sparse_attn_indexer':'a94f115e837a16fbaaeb67ea79157a55d49d50b7f54a0ed0048a556ad02af340'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',default='agentx-2000-epdet-plan');p.add_argument('--output',type=Path);p.add_argument('--fc1-gate',type=Path);a=p.parse_args();result=make_config(a.run_id,a.fc1_gate)
    if a.output:
        with a.output.open('x')as f:json.dump(result,f,indent=2)
    else:print(json.dumps(result,indent=2))
