import importlib.machinery
import os
import runpy
from pathlib import Path
_ORIGINAL_ROOT = "/home/zoujiarui/aiinfra/task4"
_EXPERIMENT_ROOT = '/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127'
_loader_code = importlib.machinery.SourceFileLoader.get_code
def _experiment_code(self, fullname):
    path = str(Path(self.path).resolve())
    if path.startswith(_EXPERIMENT_ROOT + "/runtime/") and path.endswith(".py"):
        source = Path(path).read_text().replace(_ORIGINAL_ROOT, _EXPERIMENT_ROOT)
        return compile(source, self.path, "exec", dont_inherit=True)
    return _loader_code(self, fullname)
importlib.machinery.SourceFileLoader.get_code = _experiment_code
_path_read_text = Path.read_text
def _experiment_read_text(self, *args, **kwargs):
    value = _path_read_text(self, *args, **kwargs)
    path = str(self.resolve())
    if path.startswith(_EXPERIMENT_ROOT + "/runtime/") and path.endswith(".json"):
        value = value.replace(_ORIGINAL_ROOT + "/runtime/", _EXPERIMENT_ROOT + "/runtime/")
    return value
Path.read_text = _experiment_read_text
if os.environ.get("TASK4_RUNTIME") == "1":
    _entry = Path(_EXPERIMENT_ROOT + "/runtime/reference_bootstrap.py")
    _source = _entry.read_text().replace(_ORIGINAL_ROOT, _EXPERIMENT_ROOT)
    exec(compile(_source, str(_entry), "exec", dont_inherit=True), {"__name__": "__main__", "__file__": str(_entry)})
