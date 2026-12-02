"""Exact prefill-child startup compatibility before vLLM/spawn config import."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefilltiled.contracts import verify
verify(os.environ['TASK4_PREFILL_TILED_SHA256'])
from prefilltiled import config_compat
config_compat.install()
from vllm.entrypoints.cli.main import main
if __name__=='__main__':main()
