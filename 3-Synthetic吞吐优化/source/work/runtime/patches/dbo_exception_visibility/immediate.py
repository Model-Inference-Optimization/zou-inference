"""Task3 DBO immediate stderr exceptions; install after aligned_inputs."""
from __future__ import annotations
import __future__, ast, inspect, linecache, os, sys, textwrap, threading, traceback
from pathlib import Path

def report_exception(lane, for_capture, error):
    try:
        sys.stderr.write(f"[task3 DBO lane exception] pid={os.getpid()} thread={threading.get_ident()} lane={lane} capture={for_capture}\n")
        traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
        sys.stderr.flush()
    except BaseException:
        pass

def transform(source):
    tree=ast.parse(textwrap.dedent(source))
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    if len(functions)!=1 or functions[0].name!="begin_capturable_run":
        raise RuntimeError("Expected one begin_capturable_run method")
    count=0
    class Rewrite(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            nonlocal count
            if node.name!="run_ubatch": return self.generic_visit(node)
            for handler in (n for n in ast.walk(node) if isinstance(n,ast.ExceptHandler)):
                rewritten=[]
                for statement in handler.body:
                    rewritten.append(statement)
                    if (isinstance(statement,ast.Assign) and len(statement.targets)==1
                        and ast.unparse(statement.targets[0])=="errors[ubatch_context.id]"
                        and isinstance(statement.value,ast.Name) and statement.value.id==handler.name):
                        extra=ast.parse("_task3_dbo_report_exception(ubatch_context.id, for_capture, "+handler.name+")").body[0]
                        rewritten.append(ast.copy_location(extra,statement))
                        count+=1
                handler.body=rewritten
            return node
    Rewrite().visit(tree)
    if count!=1: raise RuntimeError(f"Expected one lane exception, found {count}")
    return ast.unparse(ast.fix_missing_locations(tree))+"\n"

def make_replacement(current,reporter=report_exception):
    if getattr(current,"_task3_immediate_exception_log",False): return current
    if current.__closure__: raise RuntimeError("Cannot rebuild a runner with a closure")
    source=transform(inspect.getsource(current))
    filename=str(Path(__file__).with_name("<immediate_dbo_exceptions>"))
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    namespace=dict(current.__globals__)
    namespace["_task3_dbo_report_exception"]=reporter
    staged={}
    exec(compile(source,filename,"exec",flags=__future__.annotations.compiler_flag,dont_inherit=True),namespace,staged)
    replacement=staged["begin_capturable_run"]
    replacement.__name__=current.__name__
    replacement.__qualname__=current.__qualname__
    replacement.__module__=current.__module__
    replacement._task3_immediate_exception_log=True
    return replacement

def install():
    from vllm.v1.worker.gpu import ubatch_utils as ub
    current=ub.UBatchRunner.begin_capturable_run
    ub.UBatchRunner.begin_capturable_run=make_replacement(current)
    sys.stderr.write(f"[task3 DBO immediate exceptions installed] pid={os.getpid()} source={current.__code__.co_filename}\n")
    sys.stderr.flush()
    return {"installed":True,"scheduling_changed":False,"source":current.__code__.co_filename}
