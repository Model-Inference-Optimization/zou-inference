"""Default-inert exact parent16request gate plus allfour tiled status."""
import argparse,importlib.util,json,sys,types
from pathlib import Path
from tileddecode.contracts import PARENT,PACKAGE,W,RESULTS,verify,receipt,sha,require
import build_config
WORKER='tileddecode.worker.TiledDecodeWorker'
OLD="new=\"extension!='nativedbo.worker.NativeDBOWorker'\""
NEW="new=\"extension!='tileddecode.worker.TiledDecodeWorker'\""


def run(directory,fixture):
    cfg=json.loads((directory/'effective-config.json').read_text());e=cfg['environment']
    def build(run,*args):return build_config.build(run,Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_MOE_ADMISSION_RECEIPT']),Path(e['TASK4_TILED_DECODE_GATE']))
    require(cfg==build(directory.name),'Exacttiledreceipt/config')
    own=verify(e['TASK4_TILED_DECODE_SHA256']);locked=json.loads((directory/'source-manifest.json').read_text())
    for p,h in own.items():require(locked.get(p)==h,'Childlaunchsource absent '+p)
    gate=receipt(e['TASK4_TILED_DECODE_GATE'],e['TASK4_TILED_DECODE_GATE_SHA256']);require(locked.get(gate['path'])==gate['sha256'],'Actualtiledreceipt source lock')
    raw=(PARENT/'run_gate.py').read_text();manifest=json.loads((PARENT/'manifest.json').read_text())['files'];require(sha(PARENT/'run_gate.py')==manifest['run_gate.py'],'Exactparentcontroller source')
    require(raw.count(OLD)==1,'Exactone worker literal in parentcontroller');adapted=raw.replace(OLD,NEW,1);require(adapted.replace(NEW,OLD,1)==raw,'Reversibleliteralonly')
    prior=list(sys.path)
    try:
        sys.path.insert(0,str(PARENT))
        module=types.ModuleType('_tiled_original_native_dbo_controller');module.__file__=str(PARENT/'run_gate.py');exec(compile(adapted,module.__file__,'exec'),module.__dict__)
        module.WORKER=WORKER
        original_load=module.load
        def load(name,path):
            if name=='_native_dbo_current_build':return types.SimpleNamespace(build=build)
            return original_load(name,path)
        module.load=load
        original_snapshot=module.snapshot
        def snapshot(d):
            base=original_snapshot(d)
            current=json.loads((d/'source-manifest.json').read_text())
            for p,h in own.items():require(current.get(p)==h and sha(p)==h,'Tiledsource drift '+p)
            return base
        module.snapshot=snapshot
        original_statuses=module.statuses
        def statuses(d,label):
            rows=original_statuses(d,label)
            for row in rows:
                s=row['tiled_decode'];require(s['active']and s['qualification_status_ok']and s['guards']and s['error_code']==0 and not s['failures']and s['fullwidth']==81920,'Allfour tiled decode sticky status')
            return rows
        module.statuses=statuses
        module.run(directory,fixture)
        initial=[json.loads((directory/'dbo-status-initial'/f'rank{r}.json').read_text())for r in range(4)]
        final=[json.loads((directory/'dbo-status-output2'/f'rank{r}.json').read_text())for r in range(4)]
        advances={str(r):final[r]['tiled_decode']['calls']-initial[r]['tiled_decode']['calls']for r in range(4)}
        require(sum(advances.values())>0 and all(v>=0 for v in advances.values()),'Actualtileddecode graph/eager calls must advance')
        with(directory/'tiled-native-dbo-controller-complete.json').open('x')as f:json.dump(dict(passed=True,all4_status=True,tiled_calls_advance=advances,original_parent16requests=True,formal_eligible=False,longoutput1024_qualified=False,prefix_qualified=False),f,indent=2)
    finally:sys.path[:]=prior


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--service-dir',type=Path);p.add_argument('--fixture',type=Path,default=W/'configs/k6-quality-prompts-20261130T1014.json');a=p.parse_args()
    if not a.run:print(json.dumps(dict(run=False,network=False,GPU_used=False,requests=dict(target=8,output=8),all4_tiled_status_required=True,formal_eligible=False)))
    else:require(a.service_dir is not None,'Explicitownedreadyservice');run(a.service_dir.resolve(),a.fixture.resolve())
