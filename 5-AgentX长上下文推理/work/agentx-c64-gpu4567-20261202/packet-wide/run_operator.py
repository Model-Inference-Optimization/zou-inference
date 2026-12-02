import argparse,json,os,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--run',action='store_true');a.add_argument('--output',type=Path);x=a.parse_args()
 if not x.run:print(json.dumps(dict(run=False,GPU_used=False,network=False)));sys.exit(0)
 assert x.output and x.output.resolve().parent==Path('/home/zoujiarui/aiinfra/task4/results') and not x.output.exists(),'Fresh operator result under task4/results only'
 rows=subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
 assert len(rows)==4 and {int(z.split(',')[0])for z in rows}=={4,5,6,7}and all(int(z.split(',')[1])==0 for z in rows),rows
 os.execv('/bin/bash',['/bin/bash',str(P/'operator/run.sh'),str(x.output.resolve()),'--sizes','0,7,31,128;32,32,32,32;48,48,48,48;64,64,64,64;96,96,96,96;128,128,128,128;512,512,512,512;1072,1072,1072,1072;2144,2144,2144,2144;4288,4288,4288,4288;8576,8576,8576,8576;0,0,0,8576;0,0,4288,8576','--operator-graph'])
