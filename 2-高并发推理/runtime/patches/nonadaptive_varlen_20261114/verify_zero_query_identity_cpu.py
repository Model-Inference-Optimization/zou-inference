"""CPU regression for sitecustomize alias versus duplicate package import."""
import ast,importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace as S
HERE=Path(__file__).resolve().parent
TASK=HERE.parents[2]
V=TASK/"runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m
    spec.loader.exec_module(m);return m
overlay=load("task3_alias_regression",HERE/"overlay.py")
path=TASK/"runtime/patches/dbo_varlen_research/zero_query_nightly.py"
alias=load("task3_sparse_zero_nightly",path)
duplicate=load("dbo_varlen_research.zero_query_nightly",path)
assert alias.forward_sparse_nonempty is not duplicate.forward_sparse_nonempty
native_path=V/"models/deepseek_v4/nvidia/flashinfer_sparse.py"
tree=ast.parse(native_path.read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="DeepseekV4FlashInferSM120Attention")
node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_forward_sparse_impl")
native_ns={"__name__":"vllm.models.deepseek_v4.nvidia.flashinfer_sparse"}
mod=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),node],type_ignores=[])
exec(compile(ast.fix_missing_locations(mod),str(native_path),"exec"),native_ns)
backend=S(_forward_sparse_impl=alias.forward_sparse_nonempty,
          _task3_original_sparse_impl=native_ns["_forward_sparse_impl"])
alias._installed=True
state=overlay.validate_zero_query_dispatch(backend,V)
assert state["module"]=="task3_sparse_zero_nightly"
# A second module import is inert and cannot invalidate the live alias binding.
assert not duplicate._installed and state["installed"]
negative=0
for owner,key,bad in [(alias,"_installed",False),(alias,"__file__",str(HERE/"overlay.py")),
 (backend,"_forward_sparse_impl",duplicate.forward_sparse_nonempty),
 (backend,"_task3_original_sparse_impl",lambda:None)]:
    original=getattr(owner,key);setattr(owner,key,bad)
    try:overlay.validate_zero_query_dispatch(backend,V)
    except RuntimeError:negative+=1
    else:raise AssertionError("invalid runtime binding accepted")
    finally:setattr(owner,key,original)
result={"CPU_only":True,"same_source_distinct_import_identity_reproduced":True,
        "installed_sitecustomize_alias_accepted":True,
        "duplicate_package_import_inert":True,"invalid_binding_rejections":negative,
        "zero_query_source_sha256":state["sha256"],"service_or_GPU_action":False}
(HERE/"zero-query-identity-cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
