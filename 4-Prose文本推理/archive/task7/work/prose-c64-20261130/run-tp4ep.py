from experiment import *
import shutil
for layout in ["linear","roundrobin"]:
 assert json.loads((BASE/("tp4-ep-component-"+layout+"-r1")/"result.json").read_text())["phase"]=="completed"
values=subprocess.check_output(["nvidia-smi","-i","4,5,6,7","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
assert all(int(x)<1000 for x in values.splitlines())
control=W/"tuning/tp4ep-control.json"
control.write_text(json.dumps({"interval":1,"token_budget":4096,"long_prefill_threshold":0,"cache_window":0}))
config={"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","max_prefill_cudagraph_capture_tokens":8192}
pid=start("tp4-ep4-k2-simple16",["--scheduler-cls","prose_tuning_scheduler.TunableDecodeFirstScheduler","--compilation-config",json.dumps(config),"--prefix-cache-retention-interval","1024","--enable-expert-parallel","--all2all-backend","allgather_reducescatter"],{"PROSE_PATCH_PATH":str(W/"tp4-ep")+":"+str(W/"tuning"),"PROSE_ENABLE_B12X_TP4_EP":"1","PROSE_SCHED_CONTROL":str(control),"VLLM_USE_BREAKABLE_CUDAGRAPH":"1","NCCL_PROTO":"AllReduce:Simple","NCCL_MIN_NCHANNELS":"16","NCCL_MAX_NCHANNELS":"16"})
(W/"current-service.pid").write_text(str(pid))
shutil.copy2(str(control)+".applied.json",BASE/"tp4-ep4-k2-simple16/scheduler-applied.json")
