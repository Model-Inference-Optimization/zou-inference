"""Exact source-only startup, installs AgRs compatibility before vLLM import."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
manifest=HERE/'manifest.json'
if sha256(manifest.read_bytes()).hexdigest()!=os.environ.get('TASK4_PACKET_DBO_SHA256'):
    raise RuntimeError('Exact source-only native DBO package optin')
for name,want in json.loads(manifest.read_text())['files'].items():
    if sha256((HERE/name).read_bytes()).hexdigest()!=want:
        raise RuntimeError('Native DBO startup source drift '+name)
import config_compat
config_compat.install()
from vllm.entrypoints.cli.main import main

if __name__=='__main__':main()
