from pathlib import Path
import hashlib,json
def verify_sources():
    pins=json.loads(Path(__file__).with_name('source-manifest.json').read_text())
    for name,digest in pins.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise RuntimeError('RS source drift: '+name)
    return pins
