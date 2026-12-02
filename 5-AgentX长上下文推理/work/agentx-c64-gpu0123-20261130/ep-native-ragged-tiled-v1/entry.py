"""Install only exact combined-worker early compatibility, including spawn."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from raggedtiled.contracts import verify
verify(os.environ['TASK4_RAGGED_TILED_SHA256'])
from raggedtiled import config_compat
config_compat.install()
from vllm.entrypoints.cli.main import main
if __name__ == '__main__':
    main()
