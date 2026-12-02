from pathlib import Path
import hashlib,json
def verify():
 r=Path(__file__).resolve().parent
 m=json.loads((r/'source-manifest.json').read_text())
 for f,h in m['source_sha256'].items():
  assert hashlib.sha256((r.parents[2]/f).read_bytes()).hexdigest()==h,f
 for f,h in m['generated_sha256'].items():
  assert hashlib.sha256((r/f).read_bytes()).hexdigest()==h,f
 return m
