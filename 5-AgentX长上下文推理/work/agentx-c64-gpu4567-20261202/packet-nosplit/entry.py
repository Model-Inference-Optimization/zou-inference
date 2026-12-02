"""GPU4567 bootstrap; original verified no-ragged model and cache stack."""
import json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify
verify.verify()
import device_rebind
device_rebind.install()
old=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-performance-cache-v1');sys.path.insert(0,str(old))
from contracts import verify,verify_base,require
verify(os.environ['TASK4_NATIVE_CACHE_SHA256']);base=json.loads(os.environ['TASK4_CACHE_BASEPINS']);verify_base(base)
require(os.environ[base['manifest_env']]==base['manifest_sha256'],'Actual base package optin')
require('vllm.config.vllm'not in sys.modules,'Actual compatibility before config')
device_rebind.load_compat(base['compat']).install()
import modules
modules.install()
import startup
startup.install()
import importlib.util
hook=Path("/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/nosplit/no_split.py")
spec=importlib.util.spec_from_file_location('_task4_exact_parent_no_split',hook)
no_split=importlib.util.module_from_spec(spec);sys.modules[spec.name]=no_split;spec.loader.exec_module(no_split)
no_split.install()
from vllm.entrypoints.cli.main import main
if __name__=='__main__':main()
