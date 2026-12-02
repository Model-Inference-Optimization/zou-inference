#!/usr/bin/env python3
"""Use the new ingress receipt to invoke the pinned AgentX C64 client. --run submits once."""
import argparse,importlib.util,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--service-dir',type=Path,required=True);p.add_argument('--label',default='agentx-c64-01');p.add_argument('--run',action='store_true');a=p.parse_args()
 service=a.service_dir.resolve()
 if not a.label.startswith('agentx-c64-') or '/' in a.label or a.label in {'.','..'}:raise ValueError('Use a fresh agentx-c64-* label')
 spec=importlib.util.spec_from_file_location('agentx4567bench',HERE/'bench_c64.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 current=m.service_snapshot(service,live=a.run)
 endpoint_path=service/'ingress4567/endpoint.json'
 if endpoint_path.exists():
  endpoint=json.loads(endpoint_path.read_text())
  if endpoint.get('service')!=current or endpoint.get('gateway_port')!=18132 or endpoint.get('upstream_port')!=18131:raise ValueError('Ingress receipt does not bind this service generation')
  url=endpoint['model_url']
 elif a.run:raise ValueError('Start the dedicated ingress first; endpoint receipt missing')
 else:url='https://pending-new-gpu4567-ingress.invalid/v1'
 sys.argv=[str(HERE/'bench_c64.py'),'--service-dir',str(service),'--model-url',url,'--out',str(service/a.label),'--existing-auth']+(['--run'] if a.run else [])
 return m.main()
if __name__=='__main__':
 try:raise SystemExit(main())
 except Exception as e:raise SystemExit(type(e).__name__+': '+str(e))
