"""Add existing-qualified packet shapes to target graph capture; no math change."""
import functools,hashlib,json,sys
from pathlib import Path
from decode_padding.extension import DecodePaddingWorkerExtension
EXTRA=(35,45,50,55,60,65,70,75)
def expanded(old,query_len,limit):
    return sorted(set(old)|{n for n in EXTRA if query_len==5 and n<=limit})
class DecodeBinsWorkerExtension(DecodePaddingWorkerExtension):
    def init_worker_extension(self):
        from vllm.config import VllmConfig
        from balanced_k4_20261115.overlay import eligible
        if not eligible(self.vllm_config):raise RuntimeError('qualified runtime required')
        pins=json.loads(Path(__file__).with_name('pins.json').read_text())
        for path,digest in pins.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise RuntimeError('decode bins source drift: '+path)
        original=VllmConfig.get_varlen_decode_cudagraph_token_sizes
        if hasattr(original,'__wrapped__'):raise RuntimeError('fresh native grid method required')
        @functools.wraps(original)
        def grid(config,query_len):
            old=original(config,query_len)
            if not eligible(config) or query_len!=5:return old
            limit=min(config.compilation_config.max_decode_cudagraph_capture_requests*query_len,config.scheduler_config.max_num_batched_tokens,config.compilation_config.max_decode_cudagraph_capture_tokens or 160)
            return expanded(old,query_len,limit)
        VllmConfig.get_varlen_decode_cudagraph_token_sizes=grid
        super().init_worker_extension()
        self._c64_decode_bins={'old':original(self.vllm_config,5),'new':grid(self.vllm_config,5),'additional_collectives':0,'pins':pins}
        print('[c64-decode-bins] '+json.dumps(self._c64_decode_bins),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status();result['decode_bins']=self._c64_decode_bins
        return result
