"""Exact fresh no-ragged compatibility before vLLM config, including spawn."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from raggedoff.contracts import verify
verify(os.environ['TASK4_PREFILL_NO_RAGGED_SHA256'])
from raggedoff import config_compat
config_compat.install()
from vllm.entrypoints.cli.main import main
if __name__=='__main__':main()
