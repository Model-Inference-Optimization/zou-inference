import experiment as e
from mixed_quality import mixed_canary
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,shutil,hashlib
probe=e.BASE/'int8-g8-r1'
assert json.loads((probe/'exit.json').read_text())['returncode']==0
overlay=e.W/'int8-g8-snapshot-r1'
shutil.copytree(e.W/'fp8-communication',overlay,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
sum_source=(overlay/'sum_op.py').read_text().replace('import transport','import int8_transport as transport')
(overlay/'sum_op.py').write_text(sum_source)
e.save(overlay/'source-manifest.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in overlay.iterdir() if p.is_file()})
source=e.BASE/'ep4-fp8sum1024-r1/extended-quality.json';prompts=json.loads(source.read_text())
native=e.golden
def qualify(r):
 native(r);mixed=mixed_canary(r)
 if not all(x['known_answer_pass'] for x in mixed):raise RuntimeError('INT8 G8 mixed canary failed')
 def run(x):
  response=json.loads(e.request('/v1/chat/completions',x['request'],180));actual=response['choices'][0]['message'].get('content','').strip()
  return {'label':x['label'],'request':x['request'],'expected':x['expected'],'actual':actual,'response':response,'known_answer_pass':actual==x['expected']}
 with ThreadPoolExecutor(max_workers=4) as pool:answers=list(pool.map(run,prompts))
 e.save(r/'extended-quality.json',answers);print('INT8_G8_QUALITY',sum(x['known_answer_pass'] for x in answers),'/',len(answers),flush=True)
 if not all(x['known_answer_pass'] for x in answers):raise RuntimeError('INT8 G8 retrieval regression')
e.golden=qualify
result=e.start('ep4-int8-g8-r1',4096,['--prefix-cache-retention-interval','4096'],{'PROSE_PATCH_PATH':str(overlay)+':'+str(e.W)+':'+str(e.OLD/'tp4-ep')+':'+str(e.OLD/'tuning'),'PROSE_FP8_TP_SUM':'1','PROSE_FP8_SUM_SITE':'both','PROSE_FP8_SUM_MIN_ROWS':'1024'})
print('INT8_G8_FORMAL_COMPLETE',result['window_tps'],flush=True)
if result['valid'] and result['err']==0 and result['window_tps']>=1000:
 repeats=[]
 for i in [2,3]:
  r=e.BASE/('ep4-int8-g8-r'+str(i));r.mkdir(exist_ok=False);repeats.append(e.official(r))
 e.save(e.W/'threshold-candidate.json',{'first':result,'repeats':repeats,'activation_transport':'INT8 G8 SUM only'})
