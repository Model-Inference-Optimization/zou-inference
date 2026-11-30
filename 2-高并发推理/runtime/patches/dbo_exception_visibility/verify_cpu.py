"""CPU-only verification; no torch import or service actions."""
import ast,contextlib,importlib.util,io,linecache
from pathlib import Path
from immediate import make_replacement,report_exception,transform
sample="""def begin_capturable_run(self, model, for_capture=False):
    errors = {}
    outputs = {}
    def run_ubatch(ubatch_context):
        try:
            outputs[ubatch_context.id] = model()
        except BaseException as e:
            errors[ubatch_context.id] = e
    run_ubatch(self)
    return errors, outputs
"""
name="<task3_exception_cpu_fixture>"
linecache.cache[name]=(len(sample),None,sample.splitlines(keepends=True),name)
namespace={}
exec(compile(sample,name,"exec"),namespace)
seen=[]
original=namespace["begin_capturable_run"]
changed=make_replacement(original,lambda *args:seen.append(args))
ctx=type("Context",(),{"id":1})()
error=ValueError("CPU marker")
def fail(): raise error
errors,outputs=changed(ctx,fail,False)
assert errors[1] is error and outputs=={} and seen==[(1,False,error)]
assert make_replacement(changed) is changed
seen.clear()
assert changed(ctx,lambda:42)==({},{1:42}) and seen==[]
class Remove(ast.NodeTransformer):
    def visit_Expr(self,n):
        if isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=="_task3_dbo_report_exception":return None
        return n
assert ast.dump(ast.parse(sample))==ast.dump(Remove().visit(ast.parse(transform(sample))))
sink=io.StringIO()
try: raise ValueError("visible marker")
except ValueError as e:
    with contextlib.redirect_stderr(sink):report_exception(1,False,e)
assert "lane=1 capture=False" in sink.getvalue() and "Traceback" in sink.getvalue() and "ValueError: visible marker" in sink.getvalue()
try: transform(sample.replace("errors[ubatch_context.id] = e","pass"))
except RuntimeError: pass
else: raise AssertionError("missing anchor not rejected")
root=Path(__file__).resolve().parents[3]
native=root/"runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/v1/worker/gpu/ubatch_utils.py"
native_source=native.read_text()
runner=next(n for n in ast.parse(native_source).body if isinstance(n,ast.ClassDef) and n.name=="UBatchRunner")
method=next(n for n in runner.body if isinstance(n,ast.FunctionDef) and n.name=="begin_capturable_run")
transform(ast.unparse(method))
spec=importlib.util.spec_from_file_location("cpu_aligned",root/"runtime/patches/dbo_varlen_research/aligned_inputs.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
aligned=module.transformed_methods(native_source)
transform(ast.unparse(next(n for n in aligned.body if n.name=="begin_capturable_run")))
print("PASS: failure identity, immediate callback, success unchanged, idempotence, AST-only logging delta, stderr traceback, missing anchor rejection, native and aligned source")
