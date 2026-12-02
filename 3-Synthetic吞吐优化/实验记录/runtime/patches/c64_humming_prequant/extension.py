"""Fresh Humming service plus scoped MXFP8 pre-AG PF; no model math changes."""
from pathlib import Path
import json,os
from c64_humming_service.extension import HummingServiceExtension

class HummingPrequantServiceExtension(HummingServiceExtension):
    def init_worker_extension(self):
        from .integrity import verify
        verify()
        super().init_worker_extension()
        from .pf import install
        self._humming_prequant=install(self)
    def task3_execution_pipeline_status(self):
        base=super().task3_execution_pipeline_status()
        from .pf import status
        base['humming_prequant']=status()
        return base
    def humming_prequant_metadata(self,label):
        if not label or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for x in label):raise ValueError('Simple evidence label required')
        from .pf import status
        from vllm.distributed import get_dp_group
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
        rank=get_dp_group().rank_in_group;layers=[]
        for name,layer in self.model_runner.model.named_modules():
            kernel=getattr(getattr(layer,'quant_method',None),'moe_kernel',None)
            if kernel is None:continue
            ex=kernel.fused_experts;pf=kernel.prepare_finalize
            if type(ex) is not HummingGroupedExperts or not getattr(pf,'_c64_humming_prequant',False):raise RuntimeError('Unconverted actual Humming layer '+name)
            layers.append({'name':name,'experts_class':type(ex).__module__+'.'+type(ex).__name__,'pf_class':type(pf).__module__+'.'+type(pf).__name__,'quant_identity':pf._pq_quant is ex.quant_config,'python_calls_not_graph_replays':dict(pf._pq_stats),'observed':pf._pq_observed})
        if len(layers)!=43:raise RuntimeError('Expected all43 routed layers')
        rec={'rank':rank,'layers':layers,'status':status(),'numerical_qualified':False,'full_model_quality_established':False}
        root=Path(__file__).resolve().parents[3];out=root/'results'/os.environ['SYN_HUMMING_RUN_ID']/('prequant-metadata-'+label);out.mkdir(exist_ok=True)
        p=out/f'rank{rank}.json'
        with p.open('x') as f:json.dump(rec,f,indent=2)
        return {'rank':rank,'metadata_file':str(p)}
