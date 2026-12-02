"""Fresh Humming base + scoped singlepacket PF; parent prequant factory not installed."""
from pathlib import Path
import json,os,re
from c64_humming_service.extension import HummingServiceExtension
class HummingSinglePacketServiceExtension(HummingServiceExtension):
    def init_worker_extension(self):
        from .integrity import verify
        verify()
        super().init_worker_extension()
        from .pf import install
        self._humming_singlepacket=install(self)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        from .pf import status
        result['humming_singlepacket']=status()
        return result
    def humming_singlepacket_metadata(self,label):
        if not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label):raise ValueError('Simple evidence label required')
        from vllm.distributed import get_dp_group
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
        from .pf import _CLASS,status
        rows=[];target=set()
        for name,layer in self.model_runner.model.named_modules():
            kernel=getattr(getattr(layer,'quant_method',None),'moe_kernel',None)
            if kernel is None:continue
            ex=kernel.fused_experts;pf=kernel.prepare_finalize
            if type(ex) is not HummingGroupedExperts or type(pf) is not _CLASS or pf._pq_quant is not ex.quant_config:raise RuntimeError('Actual native expert/PF identity changed '+name)
            match=re.search(r'(?:^|\.)layers\.(\d+)\.ffn\.experts(?:\.|$)',name)
            if match and not any(s in name for s in ('draft','mtp','speculator')):target.add(int(match.group(1)))
            rows.append({'name':name,'expert_class':type(ex).__module__+'.'+type(ex).__name__,'pf_class':type(pf).__module__+'.'+type(pf).__name__,'quant_identity':True,'quant_observed':pf._pq_observed,'packet_observed':pf._sp_observed,'python_calls_not_graph_replays':dict(pf._pq_stats)})
        if target!=set(range(43)):raise RuntimeError('Expected actual target layer indices0..42: '+str(sorted(target)))
        rank=get_dp_group().rank_in_group
        rec={'rank':rank,'target_layer_indices':sorted(target),'actual_instance_count':len(rows),'instances_include_draft_if_present':True,'layers':rows,'status':status(),'full_model_quality_established':False,'formal_score':None}
        root=Path(__file__).resolve().parents[3];out=root/'results'/os.environ['SYN_HUMMING_RUN_ID']/('singlepacket-metadata-'+label);out.mkdir(exist_ok=True)
        file=out/f'rank{rank}.json'
        with file.open('x') as f:json.dump(rec,f,indent=2)
        return {'rank':rank,'metadata_file':str(file)}
