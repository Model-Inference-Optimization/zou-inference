from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
def verify(vllm_root):
    observed={}
    for name,expected in json.loads((HERE/'native-pins.json').read_text()).items():
        got=hashlib.sha256((Path(vllm_root)/name).read_bytes()).hexdigest()
        if got!=expected:raise RuntimeError('Native source drift: '+name)
        observed[name]=got
    for name,expected in json.loads((HERE/'proposal-pins.json').read_text()).items():
        got=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        if got!=expected:raise RuntimeError('Candidate source drift: '+name)
    return observed
