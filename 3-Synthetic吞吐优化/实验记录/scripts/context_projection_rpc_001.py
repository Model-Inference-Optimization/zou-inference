from pathlib import Path
import urllib.request,json,datetime,traceback
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
p=R/'records/context-projection-gate-001-rpc.json'
assert not p.exists()
req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'context_projection_gate','args':[],'kwargs':{'generations':2}}).encode(),headers={'Content-Type':'application/json'})
try:
 with urllib.request.urlopen(req,timeout=600) as f:x=json.load(f)
 p.write_text(json.dumps(x,indent=2));print('RPC complete',flush=True)
except BaseException:
 (R/'records/context-projection-gate-001-rpc-error.txt').write_text(traceback.format_exc());raise
