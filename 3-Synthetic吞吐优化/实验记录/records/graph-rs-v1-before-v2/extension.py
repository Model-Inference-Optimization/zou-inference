"""Fresh V2 initialization, then capture-only scoped PF class derivation."""
from pathlib import Path
import json
import os
import re
from c64_humming_singlepacket.extension import HummingSinglePacketServiceExtension


class HummingGraphRSServiceExtension(HummingSinglePacketServiceExtension):
    def init_worker_extension(self):
        from .integrity import verify
        verify()
        super().init_worker_extension()
        from .graph_rs import install
        self._humming_graph_rs = install(self)

    def task3_execution_pipeline_status(self):
        result = super().task3_execution_pipeline_status()
        from .graph_rs import status
        result['humming_graph_rs'] = status()
        return result

    def humming_graph_rs_metadata(self, label):
        if not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label):
            raise ValueError('Simple evidence label required')
        from vllm.distributed import get_dp_group
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
        from .graph_rs import _CLASS, status
        rows, target = [], set()
        for name, layer in self.model_runner.model.named_modules():
            kernel = getattr(getattr(layer, 'quant_method', None), 'moe_kernel', None)
            if kernel is None:
                continue
            experts, pf = kernel.fused_experts, kernel.prepare_finalize
            if (type(experts) is not HummingGroupedExperts or type(pf) is not _CLASS or
                    not pf._c64_humming_graph_rs or pf._pq_quant is not experts.quant_config):
                raise RuntimeError('Actual expert/PF identity changed ' + name)
            match = re.search(r'(?:^|\.)layers\.(\d+)\.ffn\.experts(?:\.|$)', name)
            if match and not any(s in name for s in ('draft', 'mtp', 'speculator')):
                target.add(int(match.group(1)))
            rows.append({
                'name': name, 'expert_class': type(experts).__module__ + '.' + type(experts).__name__,
                'pf_class': type(pf).__module__ + '.' + type(pf).__name__,
                'quant_identity': True, 'packet_observed': pf._sp_observed,
                'graph_rs_observed': pf._grs_observed,
                'graph_rs_python_calls_not_replays': dict(pf._grs_stats),
            })
        if target != set(range(43)):
            raise RuntimeError('Expected actual target layers0..42 ' + str(sorted(target)))
        rank = get_dp_group().rank_in_group
        rec = {'rank': rank, 'target_layer_indices': sorted(target),
               'actual_instance_count': len(rows), 'layers': rows, 'status': status(),
               'gpu_qualified': False, 'full_model_qualified': False, 'formal_score': None}
        root = Path(__file__).resolve().parents[3]
        out = root / 'results' / os.environ['SYN_HUMMING_RUN_ID'] / ('graph-rs-metadata-' + label)
        out.mkdir(exist_ok=True)
        file = out / f'rank{rank}.json'
        with file.open('x') as f:
            json.dump(rec, f, indent=2)
        return {'rank': rank, 'metadata_file': str(file)}
