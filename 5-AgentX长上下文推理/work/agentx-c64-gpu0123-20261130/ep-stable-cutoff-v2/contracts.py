"""CPU-only exact dependencies and actual primitive GPU receipt validation."""
from hashlib import sha256
import json
from pathlib import Path

W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
RESULTS=W.parents[1]/'results'
PARENT=W/'ep-native-deterministic-v2';CANONICAL=W/'ep-canonical-topk';PRIMITIVE=W/'stable-cutoff-primitive-v2'
PACKAGE=W/'ep-stable-cutoff-v2'
PINS={PARENT:'ed4d7211f1312c426ed2e5073220d9625a24cf77ae5ae4d2f9fb7b7b5bf714b9',
      CANONICAL:'69b75ffc26e303592f7bc2b75a5f2f8997cb958649f0fa0a2fa08bd307b62a3d',
      PRIMITIVE:'481b011aecd25b5ab779b327cf5bd559ecab8ab14357878d9779698651b90d9b'}
KERNEL_SHA='1781bf3c56e4f989e348fe814fb1b0747a342251da5f63ed4403fe4cbcd0d7bf'
BINARY_SHA='5c54a51b2ebd2e03007db2a0673f58f636f17f73e57b830fe5b3ea3ec33ae8d7'


def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise RuntimeError(message)


def package_files(root,want):
    root=Path(root);m=root/'manifest.json'
    require(digest(m)==want,'Exact dependency manifest required '+str(root))
    out={str(m):want}
    for name,h in json.loads(m.read_text())['files'].items():
        p=root/name;require(not p.is_symlink()and digest(p)==h,'Dependency source drift '+str(p));out[str(p)]=h
    return out


def verify_sources():
    locked={}
    for root,want in PINS.items():locked.update(package_files(root,want))
    require(digest(PRIMITIVE/'kernel.py')==KERNEL_SHA,'Exact passed primitive kernel only')
    for name,h in json.loads((Path(__file__).parent/'stream-source-pins.json').read_text()).items():
        require(digest(name)==h,'Actual stream/profile/capture source drift '+name);locked[name]=h
    return locked


def receipt(path,want=None):
    p=Path(path)
    require(p.is_absolute()and not p.is_symlink()and p.resolve().is_relative_to(RESULTS),'Actual own GPU receipt required')
    h=digest(p);require(want is None or h==want,'Primitive receipt changed')
    data=json.loads(p.read_text())
    require(data.get('passed')is True and data.get('status')=='standalone-stable-cutoff-gate-passed','Actual passed V2 primitive gate required')
    require(data.get('model_integrated')is False and data.get('formal_eligible')is False and data.get('full_model_quality_qualified')is False,'Primitive scope receipt differs')
    require(data.get('native_binary',{}).get('sha256')==BINARY_SHA,'Actual native selector binary differs')
    mask=data.get('native_mask_contract',[])
    require(len(mask)==6 and {x.get('extent')for x in mask}=={0,1,511,512,513,1024}and all(x.get('start')==7 and x.get('local_ID_contract')is True for x in mask),'Actual nonzero-start/-inf/local ID contract incomplete')
    checks=data.get('checks',[]);names={x.get('case')for x in checks}
    mandatory={label+'r'+str(i)for label in ['all-inf-valid-extent','random513','random1024','random16384','random65536','ties-zeros-infinity','all-valid-tails0to512']for i in range(3)}
    mandatory|={'two-stream-'+mode+'-phase'+str(phase)+'s'+str(stream)for mode in['eager','graph']for phase in[0,1]for stream in[0,1]}
    require(mandatory<=names,'Full V2 random/tail/tie/graph/private-stream receipt absent')
    require(all(x.get('exact_oracle')is True and x.get('guards')is True for x in checks if x.get('case')in mandatory),'Primitive oracle/guards failed')
    require(any(x.get('case')=='nan-and-invalidgeometry'and x.get('failure_status_preserved')is True for x in checks),'Actual NaN/geometry failure status control absent')
    return dict(path=str(p),sha256=h,passed=True,primitive_manifest_sha256=PINS[PRIMITIVE],kernel_sha256=KERNEL_SHA)
