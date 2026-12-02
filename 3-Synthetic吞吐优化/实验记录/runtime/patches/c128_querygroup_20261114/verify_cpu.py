"""CPU algorithm contract: shared union equals each query's native visibility."""
import ast, hashlib, json, math
from pathlib import Path


def native_keys(pos, replay, valid, window=128):
    if not valid:
        return []
    return ([(0, k) for k in range(max(0, pos-window+1, replay), pos+1)]
            + [(1, k) for k in range((pos+1)//128)])


def grouped_keys(first, count, i, replay, valid, window=128):
    if not valid:
        return []
    pos = first+i
    main_union = range(max(0, first-window+1, replay), first+count)
    compressed_union = range((first+count)//128)
    return ([(0, k) for k in main_union if max(0, pos-window+1, replay) <= k <= pos]
            + [(1, k) for k in compressed_union if k < (pos+1)//128])


def attention(keys, q, sink):
    # Includes all 512 V dimensions, including nonzero rope positions.
    key = lambda section, k, d: math.sin((k+1)*0.07+(d+1)*0.011+section*0.3)*0.2
    logits = [sum(q[d]*key(s,k,d) for d in range(512))/math.sqrt(512) for s,k in keys]
    m = max([sink]+logits)
    w = [math.exp(x-m) for x in logits]
    den = math.exp(sink-m)+sum(w)
    return [sum(p*key(s,k,d) for p,(s,k) in zip(w,keys))/den for d in range(512)]


def main():
    r = Path(__file__).resolve().parent
    tree = ast.parse((r/"kernel.py").read_text())
    fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "make_tiles")
    namespace = {}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"make_tiles","exec"),namespace)
    make_tiles = namespace["make_tiles"]
    checks = 0
    for group in (1,2,4,8):
        for starts, nd in (([0,3,7,136,153],2),([0,1,2,3],0),([0,4096,8193],0)):
            tiles = make_tiles(starts,nd,group)
            visited = []
            for begin,req,count in tiles:
                absolute = begin+starts[nd]
                assert starts[req] <= absolute < absolute+count <= starts[req+1]
                visited.extend(range(begin,begin+count))
            assert visited == list(range(starts[-1]-starts[nd]))
            checks += 1
        for first in (0,1,124,125,126,127,128,129,253,255,256,8000,126976,131069):
            for count in range(1,group+1):
                for replay in (0,max(0,first-64),first,first+count):
                    for i in range(count):
                        for valid in (False,True):
                            assert native_keys(first+i,replay,valid)==grouped_keys(first,count,i,replay,valid)
                            checks += 1
    # Use nontrivial sinks and values in the rope output lanes.
    q=[math.cos(d*0.03)*0.1 for d in range(512)]
    for first,count,replay in ((124,4,0),(255,4,240),(126976,4,126950)):
        for i in range(count):
            a=attention(native_keys(first+i,replay,True),q,(-2,0,1,3)[i])
            b=attention(grouped_keys(first,count,i,replay,True),q,(-2,0,1,3)[i])
            assert a == b and any(abs(v)>1e-7 for v in a[448:])
            checks+=1
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in r.glob("*.py")}
    result={"passed":True,"visibility_cases":checks,"gpu_executed":False,
            "kernel_compiled":False,"source_hashes":hashes}
    (r/"cpu-contract.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
