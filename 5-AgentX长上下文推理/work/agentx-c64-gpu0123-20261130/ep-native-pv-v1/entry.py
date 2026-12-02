"""Exact PV early config compatibility, before any vLLM import; spawn-safe."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pvchild.contracts import verify
verify(os.environ['TASK4_NATIVE_PV_SHA256'])
from pvchild import config_compat
config_compat.install()
from vllm.entrypoints.cli.main import main
if __name__=='__main__':main()
