from experiment import *
from concurrent.futures import ThreadPoolExecutor
import uuid
def post(route,body):
 request=urllib.request.Request("http://127.0.0.1:18007"+route,data=json.dumps(body).encode(),headers={**HEADERS,"Content-Type":"application/json"})
 with urllib.request.urlopen(request,timeout=120) as response:return json.load(response)
def canary(directory):
 questions=[
  ("multiply","What is 17 multiplied by 23? Give only the integer.","391"),
  ("square","What is 12 multiplied by 12? Give only the integer.","144"),
  ("subtract","What is 1000 minus 237? Give only the integer.","763"),
  ("copy","Return only this exact marker: Q7M-314159-Z","Q7M-314159-Z"),
 ]
 for position in (5,600,1195):
  target="V"+uuid.uuid4().hex[:14].upper()
  records=["Record %04d: verification value X%08d."%(i,i*7927+1381) for i in range(1200)]
  records[position]="Record %04d: verification value %s."%(position,target)
  questions.append(("retrieve-"+str(position),"Given these records, return only the verification value for Record %04d.\n"%position+"\n".join(records),target))
 def run(item):
  label,prompt,expected=item
  req={"model":"deepseek-v4-flash","messages":[{"role":"user","content":prompt}],"max_tokens":64,"temperature":0,"seed":0,"chat_template_kwargs":{"thinking":False},"return_token_ids":True,"logprobs":True,"top_logprobs":3,"cache_salt":"quality-"+uuid.uuid4().hex}
  response=post("/v1/chat/completions",req)
  content=response["choices"][0]["message"].get("content","").strip()
  return {"label":label,"request":req,"response":response,"expected":expected,"actual":content,"known_answer_pass":content==expected}
 with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(run,questions))
 path=Path(directory)/"quality-canary.json";assert not path.exists()
 path.write_text(json.dumps(results,ensure_ascii=False,indent=2))
 print("known answer canary",sum(x["known_answer_pass"] for x in results),"/",len(results),flush=True)
 return results
if __name__=="__main__":
 parser=argparse.ArgumentParser();parser.add_argument("--directory",required=True);args=parser.parse_args();canary(args.directory)
