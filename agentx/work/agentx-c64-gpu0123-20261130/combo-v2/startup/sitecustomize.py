"""Fresh-process opt-in composition; native bootstrap first, then scoped router class."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

if os.environ.get('TASK4_AGENTX_RECOMPUTE_COST')=='1':
    try:
        if getattr(sys,'_agentx2000_cost_startup_complete',False):
            raise RuntimeError('Duplicate recompute-cost startup refused')
        if os.environ.get('TASK4_RUNTIME')!='1' or os.environ.get('TASK4_WORKLOAD_ROUTER')!='1':
            raise RuntimeError('Native workload runtime must be enabled')
        if getattr(sys,'_task4_workload_candidate_bootstrapped',False):
            raise RuntimeError('Original bootstrap already ran before isolated startup')
        if sys.modules.get('task4_workload_entry') is not None or sys.modules.get('task4_workload_router') is not None:
            raise RuntimeError('Workload modules loaded before startup; client freshness not established')
        here=Path(__file__).resolve().parent
        pins=json.loads((here.parent/'bootstrap-source-pins.json').read_text())
        for entry in pins['files']:
            source=(Path(entry['path']) if entry['scope']=='original' else here.parent/entry['path'])
            if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:
                raise RuntimeError('Router bootstrap source drift: '+str(source))
        original=Path('/home/zoujiarui/aiinfra/task4/runtime/candidates/workload_router/sitecustomize.py')
        # Exact original source executes once. Its configure sentinel also
        # prevents reference_bootstrap from being composed twice per process.
        runpy.run_path(str(original),run_name='_agentx2000_original_sitecustomize')
        if not getattr(sys,'_task4_workload_candidate_bootstrapped',False):
            raise RuntimeError('Original workload bootstrap did not complete')
        from task4_agentx_recompute_cost import install
        install(startup_state={'original_bootstrap_complete':True,'before_cli_main':True})
        sys._agentx2000_cost_startup_complete=True
    except BaseException as error:
        # Python site normally prints Exception and continues. Fail before
        # model/frontend creation if an explicitly requested candidate fails.
        if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
        raise SystemExit('[agentx2000-cost-startup] '+type(error).__name__+': '+str(error)) from error
