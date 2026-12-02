"""Early exact tiled-child AgRs+DBO compatibility, including spawned workers."""
from hashlib import sha256
import json,os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from tileddecode.contracts import verify
verify(os.environ['TASK4_TILED_DECODE_SHA256'])
from tileddecode import config_compat
config_compat.install()
from vllm.entrypoints.cli.main import main
if __name__=='__main__':main()
