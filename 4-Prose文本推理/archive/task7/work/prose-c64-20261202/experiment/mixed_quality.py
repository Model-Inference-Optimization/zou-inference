from experiment import *
from concurrent.futures import ThreadPoolExecutor
import uuid

def mixed_canary(directory):
 rows=['Line %04d: the public reference note contains stable ordinary words.'%i for i in range(900)]
 cases=[('head','MARKER_A7Q9','The secret marker is MARKER_A7Q9.\n'+'\n'.join(rows)+'\nReturn only the secret marker stated at the beginning.'),('tail','MARKER_B8R2','\n'.join(rows)+'\nThe secret marker is MARKER_B8R2. Return only this secret marker.'),('copy','K7P-314159-Z','Return only this exact marker: K7P-314159-Z'),('arithmetic','144','What is 12 multiplied by 12? Give only the integer.')]
 def run(item):
  label,expected,prompt=item
  body={'model':'deepseek-v4-flash','messages':[{'role':'user','content':prompt}],'max_tokens':24,'temperature':0,'seed':0,'chat_template_kwargs':{'thinking':False},'return_token_ids':True,'logprobs':True,'top_logprobs':5,'cache_salt':'prose-qualification-'+uuid.uuid4().hex}
  response=json.loads(request('/v1/chat/completions',body,180));actual=response['choices'][0]['message'].get('content','').strip()
  return {'label':label,'expected':expected,'actual':actual,'known_answer_pass':actual==expected,'request':body,'response':response}
 with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(run,cases))
 save(Path(directory)/'mixed-canary.json',results);print('MIXED_CANARY',sum(x['known_answer_pass'] for x in results),'/',len(results),flush=True)
 return results
