"""Actual model child's compatibility, then original CPU cache router, then CLI."""
import importlib.util,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contracts import verify,verify_base,require
verify(os.environ['TASK4_NATIVE_CACHE_SHA256'])
base=json.loads(os.environ['TASK4_CACHE_BASEPINS']);verify_base(base)
require(os.environ[base['manifest_env']]==base['manifest_sha256'],'Actual base package optin')
# Spawn inherits the same exact package/config identity. Never import a
# fixed nativeDBOv5 compatibility hook or call another worker initializer.
require('vllm.config.vllm'not in sys.modules,'Actual child compatibility before config')
spec=importlib.util.spec_from_file_location('_task4_actual_cache_base_config_compat',base['compat'])
compat=importlib.util.module_from_spec(spec);sys.modules[spec.name]=compat;spec.loader.exec_module(compat);compat.install()
import modules
modules.install()
import startup
startup.install()
from vllm.entrypoints.cli.main import main
if __name__=='__main__':main()
