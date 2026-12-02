"""Exact no-ragged descriptor for existing cache wrapper, no runtime import."""
import argparse,json
from pathlib import Path
from raggedoff.contracts import PACKAGE,WORKER,verify,sha,require
import config_check
def descriptor(config):
 c=json.loads(config.read_text());e=c['environment'];config_check.check(config);pins=verify(e['TASK4_PREFILL_NO_RAGGED_SHA256'])
 for key in config_check.KEYS:
  p=Path(e[key]);pins[str(p)]=sha(p)
 return dict(package=str(PACKAGE),manifest_sha256=e['TASK4_PREFILL_NO_RAGGED_SHA256'],manifest_env='TASK4_PREFILL_NO_RAGGED_SHA256',worker=WORKER,entry=str(PACKAGE/'entry.py'),compat=str(PACKAGE/'raggedoff/config_compat.py'),compat_sha256=sha(PACKAGE/'raggedoff/config_compat.py'),source_pins=pins)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 require(a.output.parent.resolve()==PACKAGE.parent/'configs'and a.output.name.endswith('.basepins.json'),'Own fresh descriptor')
 with a.output.open('x')as f:json.dump(descriptor(a.config.resolve()),f,indent=2)
