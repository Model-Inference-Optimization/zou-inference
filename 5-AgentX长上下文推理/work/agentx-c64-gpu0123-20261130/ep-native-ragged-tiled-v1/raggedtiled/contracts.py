"""Immutable ancestry and exact combined package identity; CPU/source only."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path

W = Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
RESULTS = W.parents[1] / 'results'
PARENT = W / 'ep-native-dbo-v5'
RAGGED = W / 'ep-native-ragged-v1'
TILED = W / 'ep-native-dbo-tiled-v4'
PACKAGE = W / 'ep-native-ragged-tiled-v1'
WORKER = 'raggedtiled.worker.RaggedTiledWorker'
PARENT_SHA = '45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec'
RAGGED_SHA = '4d94b6d26242c5aa1418af58fa9f1106781cb7ce0e668cb6919c9ec6eacb1e51'
TILED_SHA = '3d9593b192bda6a30572f168dcf08e7556fdf73561c794625d7f33beab988b1b'


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package(root, expected):
    manifest = root / 'manifest.json'
    require(sha(manifest) == expected, 'Exact immutable package ' + str(root))
    locked = {str(manifest): expected}
    for rel, digest in json.loads(manifest.read_text())['files'].items():
        path = root / rel
        require(not path.is_symlink() and sha(path) == digest, 'Source drift ' + str(path))
        locked[str(path)] = digest
    return locked


def verify(own_sha=None):
    locked = package(PARENT, PARENT_SHA) | package(RAGGED, RAGGED_SHA) | package(TILED, TILED_SHA)
    locked.update(package(PACKAGE, own_sha or os.environ['TASK4_RAGGED_TILED_SHA256']))
    native = load('_combined_native_contracts', PARENT / 'nativedbo/contracts.py')
    ragged = load('_combined_ragged_contracts', RAGGED / 'raggeddbo/contracts.py')
    tiled = load('_combined_tiled_contracts', TILED / 'tileddecode/contracts.py')
    locked.update(native.verify(PARENT_SHA))
    locked.update(ragged.verify(RAGGED_SHA))
    locked.update(tiled.verify(TILED_SHA))
    return locked


def tiled_receipt(path, expected=None):
    return load('_combined_tiled_receipt', TILED / 'tileddecode/contracts.py').receipt(path, expected)
