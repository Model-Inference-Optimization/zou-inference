"""Early source-pinned ragged-child config compatibility, including spawn."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from raggeddbo.contracts import verify
verify(os.environ['TASK4_NATIVE_RAGGED_SHA256'])
from raggeddbo import config_compat
config_compat.install()
from vllm.entrypoints.cli.main import main
if __name__=='__main__':main()
