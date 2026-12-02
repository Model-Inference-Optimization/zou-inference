"""Native Humming worker. No packet/B12X/weight rewrite hooks."""
from pathlib import Path
import json,os,sys
from .paths import require_server_layout
from . import overlay

FORBIDDEN=('TASK3_ENABLE_B12X_EP_RESEARCH','TASK3_B12X_EP_FUSED_MAP',
 'TASK3_AGRS_FP8_RESEARCH','TASK3_AGRS_FP8_ASYNC_BRIDGE','TASK3_AGRS_ASYNC_NIGHTLY',
 'TASK3_ENABLE_AGRS_ASYNC','TASK3_PACKET_GRAPH_OVERLAP','TASK3_PACKET_GRAPH_WHOLE_DECODE',
 'TASK3_SM120_VARLEN_INDEXER','TASK3_ADAPTIVE_SM120','TASK3_SPARSE_ZERO_QUERY',
 'TASK3_MHC_SINGLE_PASS','TASK3_C128_QUERYGROUP')

def validate_environment():
    require_server_layout()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise RuntimeError('Physical GPU0-3 only')
    if os.environ.get('TASK4_RUNTIME') not in (None,'0'):raise RuntimeError('Disable original reference bootstrap')
    for name in FORBIDDEN:
        if os.environ.get(name) not in (None,'','0'):raise RuntimeError('Conflicting inherited overlay '+name)
    if os.environ.get('SYN_HUMMING_STARTUP')!='1':raise RuntimeError('Explicit Humming startup required')
    for name in ('TASK3_DBO_ALIGN_TOKEN_MAPS','TASK3_RAGGED_PIPELINE','TASK3_MIXED_DBO_CONSENSUS','TASK3_SPARSE_ZERO_QUERY_NIGHTLY'):
        if os.environ.get(name)!='1':raise RuntimeError('Candidate required flag '+name)
    if os.environ.get('TASK3_SPEC_ADAPTIVE_VERIFICATION')!='0':raise RuntimeError('Native adaptive verification must stay off')

class HummingWorkerExtension:
    def init_worker_extension(self):
        validate_environment()
        if not overlay.eligible(self.vllm_config):raise RuntimeError('Humming exact candidate config required')
        from . import integrity,zero_query,aligned_inputs,token_alignment,immediate,agrs
        import vllm
        integrity.verify(Path(vllm.__file__).resolve().parent)
        if getattr(self.model_runner,'model',None) is not None:raise RuntimeError('Fresh pre-model worker required')
        from .context_workspace import install_context_workspace
        capacity=install_context_workspace(self)
        zero=zero_query.install()
        varlen=overlay.install(self)
        # Native NaiveDPEP async path, transport unquantizedBF16 forMXFP8Humming.
        transport=agrs.install()
        alignment=aligned_inputs.install()
        maps=token_alignment.install()
        errors=immediate.install()
        from . import mixed_overlay,ragged_overlay
        mixed=mixed_overlay.install_worker(self)
        ragged=ragged_overlay.install(self)
        self._humming_candidate={'capacity':capacity,'zero_query':zero,'varlen':varlen,
          'transport':transport,'alignment':alignment,'token_maps':maps,'errors':errors,
          'mixed':mixed,'ragged':ragged,'backend':'humming','numerical_qualified':False,
          'full_model_quality_established':False,'official_score':None,
          'dispatch':'native Humming scheme; no customFP8packet',
          'effective_dp_sync':ragged_overlay.__name__+'.compiled_sync'}
        print('[c64-humming-worker] '+json.dumps(self._humming_candidate),file=sys.stderr,flush=True)
    def task3_nonadaptive_varlen_status(self):return overlay.status()
    def task3_execution_pipeline_status(self):
        from . import ragged_overlay
        return {'humming_candidate':self._humming_candidate,'varlen':overlay.status(),'ragged':ragged_overlay.status()}
