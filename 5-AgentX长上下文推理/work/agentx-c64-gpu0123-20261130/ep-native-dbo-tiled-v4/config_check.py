"""Default-inert CPU config/source/namespace check; no vLLM/CUDA import."""
from __future__ import annotations
import argparse,importlib.machinery,importlib.util,json,os,sys
from pathlib import Path
from tileddecode.contracts import W,PARENT,PACKAGE,verify,receipt,sha,require
import build_config


def origin(module,paths):
    parts=module.split('.');search=[str(p)for p in paths];spec=None
    for index in range(len(parts)):
        name='.'.join(parts[:index+1]);spec=importlib.machinery.PathFinder.find_spec(name,search)
        require(spec is not None,'Module source not found '+name)
        if index<len(parts)-1:
            require(spec.submodule_search_locations is not None,'Expected package '+name);search=list(spec.submodule_search_locations)
    return Path(spec.origin).resolve()


def check(config):
    cfg=json.loads(config.read_text());e=cfg['environment'];argv=cfg['argv']
    require(e.get('VLLM_DBO_COMM_SMS')=='0','Zero SM reservation required for physical-count paged-MQA metadata')
    expected=build_config.build(cfg['id'],Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_MOE_ADMISSION_RECEIPT']),Path(e['TASK4_TILED_DECODE_GATE']))
    require(cfg==expected,'Actual receipt/builder configuration drift')
    locks=verify(e['TASK4_TILED_DECODE_SHA256']);paths=[PACKAGE]+[Path(x)for x in e['PYTHONPATH'].split(':')if x]
    wanted={'tileddecode.worker':PACKAGE/'tileddecode/worker.py','nativedbo.worker':PARENT/'nativedbo/worker.py',
        'epdiag.integration':W/'ep-native-deterministic-v2/epdiag/integration.py','fc1det.integration':W/'ep-deterministic-regquant-v1/fc1det/integration.py','moestream.runtime':W/'ep-moe-stream-v1/moestream/runtime.py'}
    observed={}
    for module,want in wanted.items():
        got=origin(module,paths);require(got==want.resolve(),'Actual PYTHONPATH namespace collision '+module+': '+str(got));observed[module]=dict(path=str(got),sha256=sha(got))
    from tileddecode.fc1_receipt import validate_fc1
    fc1_path=Path(e['TASK4_EP_DIAG_FC1_GATE']);validate_fc1(json.loads(fc1_path.read_text()))
    runtime_path=W/'ep-moe-stream-v1/moestream/runtime.py'
    sp=importlib.util.spec_from_file_location('_tiled_check_actual_admission',runtime_path);admission=importlib.util.module_from_spec(sp);sp.loader.exec_module(admission)
    admission_receipt=admission.pin_receipt(e['TASK4_MOE_ADMISSION_RECEIPT'],e['TASK4_MOE_ADMISSION_SHA256'])
    require(argv[1]==str(PACKAGE/'entry.py')and argv[argv.index('--worker-extension-cls')+1]=='tileddecode.worker.TiledDecodeWorker','Child earlyentry/workeridentity')
    from tileddecode import config_compat
    config_source=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/config/vllm.py')
    transformed=config_compat.patch(config_source.read_text())
    require('self.parallel_config.worker_extension_cls == "tileddecode.worker.TiledDecodeWorker"'in transformed,'Exactchildcompatworker')
    require(not any(name=='vllm'or name.startswith('vllm.')for name in sys.modules),'CPU checker must not import vLLM')
    return dict(passed=True,CPU_source_only=True,vllm_imported=False,GPU_used=False,network=False,config=str(config),config_sha256=sha(config),
        namespace_origins=observed,source_files=locks,tiled_receipt=receipt(e['TASK4_TILED_DECODE_GATE'],e['TASK4_TILED_DECODE_GATE_SHA256']),
        transformed_config_parses=True,actual_VllmConfig_instantiated=False,fc1_receipt=dict(path=str(fc1_path),sha256=sha(fc1_path)),admission_receipt=admission_receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-config-check',action='store_true');p.add_argument('--config',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.cpu_config_check:print(json.dumps(dict(check=False,GPU_used=False,network=False,vllm_imported=False)))
    else:
        require(a.config is not None,'Explicitbuiltconfig required');result=check(a.config.resolve())
        if a.output is not None:
            require(a.output.parent.resolve()==W/'configs'and a.output.name.endswith('.cpu-check.json'),'Own configs CPU receipt only')
            with a.output.open('x')as f:json.dump(result,f,indent=2)
        print(json.dumps(result,indent=2))
