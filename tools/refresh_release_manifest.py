"""Refresh release checksums for tracked files, excluding the manifest itself."""
from pathlib import Path
import hashlib
import json
import subprocess

root = Path(__file__).resolve().parents[1]
manifest = root / "RELEASE-MANIFEST.json"
data = json.loads(manifest.read_text())
tracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"]).decode().split(chr(0))
data["files"] = [
    {"path": name, "bytes": (root / name).stat().st_size,
     "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
    for name in sorted(set(tracked) - {"", "RELEASE-MANIFEST.json"})
]
manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + chr(10))
print(len(data["files"]))
