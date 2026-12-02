"""Exact native diagnostic ancestors; no active service actions."""
from hashlib import sha256
import json,os
from pathlib import Path
W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
T=W.parents[1];RESULTS=T/'results';PACKAGE=W/'ep-packet-dbo-v4'
PINS={'ep-native-deterministic-v2':'ed4d7211f1312c426ed2e5073220d9625a24cf77ae5ae4d2f9fb7b7b5bf714b9','ep-canonical-topk':'69b75ffc26e303592f7bc2b75a5f2f8997cb958649f0fa0a2fa08bd307b62a3d','stable-cutoff-primitive-v2':'481b011aecd25b5ab779b327cf5bd559ecab8ab14357878d9779698651b90d9b','ep-stable-cutoff-v2':'6093c44bfe44176d7e76b8e3884182cb7db04e345ea1cdd087fb0e200212a722','ep-stable-decode-v1':'7846133e4a49767a50e3ef163fd3ff6e1689302bf4b198c135208c21690d184c','ep-deterministic-regquant-v1':'40879845f719d1a177805cf735296506dc95b583692ec9560eacbadb61f7075c','ep-moe-stream-v1':'fa6862a11f2d125b4b5c0da4db15d56d0d8463d1c84b84fdff87195356db6dc8','ep-native-dbo-v5':'45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec'}


def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def verify(expected_manifest_sha=None):
    locks={}
    for name,want in PINS.items():
        root=W/name;mp=root/'manifest.json';require(sha(mp)==want,'Exactancestor '+name);locks[str(mp)]=want
        for rel,h in json.loads(mp.read_text())['files'].items():
            p=root/rel;require(not p.is_symlink()and sha(p)==h,'Ancestor source drift '+str(p));locks[str(p)]=h
    config=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/config/vllm.py')
    expected='cbf7bf7715a95bc927082b025b0bb5a0b0bfcc1d23719287542ad0cb08f031b8'
    require(sha(config)==expected,'Actual config compatibility source drift');locks[str(config)]=expected
    # Preserve original actual native/stream/selector/kernel source locks.
    for file in(W/'ep-native-deterministic-v2/native-pins.json',W/'ep-stable-cutoff-v2/stream-source-pins.json',W/'ep-stable-decode-v1/native-pins.json'):
        for name,record in json.loads(file.read_text()).items():
            expected=record['sha256']if isinstance(record,dict)else record
            require(sha(name)==expected,'Actual native source drift '+name);locks[name]=expected
    own=PACKAGE/'manifest.json';require(sha(own)==(expected_manifest_sha or os.environ.get('TASK4_PACKET_DBO_SHA256')),'Exact fresh nativeDBO optin')
    locks[str(own)]=sha(own)
    for rel,h in json.loads(own.read_text())['files'].items():require(sha(PACKAGE/rel)==h,'Ownsource drift '+rel);locks[str(PACKAGE/rel)]=h
    return locks
