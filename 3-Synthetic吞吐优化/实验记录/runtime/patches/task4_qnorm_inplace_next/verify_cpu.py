"""AST-only specialization proof, no torch/Triton/CUDA imports."""
import ast,hashlib,json,pathlib,sys
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4");old_path=ROOT/"runtime/patches/task4_qnorm_inplace_20261121/integration.py";new_path=pathlib.Path(__file__).with_name("integration.py");kernel_path=ROOT/"runtime/patches/workspace_reuse_20261114/qnorm_candidate.py"
old=ast.parse(old_path.read_text());new=ast.parse(new_path.read_text());kernel=ast.parse(kernel_path.read_text());fn=next(x for x in kernel.body if isinstance(x,ast.FunctionDef) and x.name=="_qnorm_rope_out_kernel")
checks={"N_unused_in_kernel":not any(isinstance(x,ast.Name) and x.id=="N" and isinstance(x.ctx,ast.Load) for x in ast.walk(fn))}
def launch(tree):
 calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Subscript) and isinstance(x.func.value,ast.Name) and x.func.value.id=="_qnorm_rope_out_kernel"]
 assert len(calls)==1;return calls[0]
a,b=launch(old),launch(new);checks["runtime_grid_unchanged"]=ast.dump(a.func)==ast.dump(b.func)
checks["specialization_zero_only"]=isinstance(b.args[4],ast.Constant) and b.args[4].value==0
b.args[4]=a.args[4];checks["all_other_program_AST_identical"]=ast.dump(old)==ast.dump(new)
checks["no_CUDA_imports"]="torch" not in sys.modules and "triton" not in sys.modules
assert all(checks.values()),checks
result=dict(passed=True,checks=checks,source_sha256=hashlib.sha256(new_path.read_bytes()).hexdigest(),prior_source_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),GPU_qualified=False,performance_claim=None)
if len(sys.argv)>1:pathlib.Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
