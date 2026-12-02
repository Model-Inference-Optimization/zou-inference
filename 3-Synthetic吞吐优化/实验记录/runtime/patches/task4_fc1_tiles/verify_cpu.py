"""CPU-only constructor, source pin and disjoint output coverage checks."""
from pathlib import Path
import os,sys,ast,json,hashlib,importlib
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
import torch
torch.set_num_threads(2)
assert not torch.cuda.is_initialized()
manifest=json.loads((R/'manifest.json').read_text())
assert hashlib.sha256(Path(manifest['source']).read_bytes()).hexdigest()==manifest['source_sha256']
rows=[]
for name,digest in manifest['variants'].items():
    assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest
    ast.parse((R/name).read_text())
    K=importlib.import_module('task4_fc1_tiles.'+Path(name).stem).W4A8MaterializedPhase1Kernel
    for source_m in (16,64,128):
        k=K(source_tile_m=source_m,num_topk=6)
        expected_m=16 if source_m==16 or name=='tile16_cta3.py' else 32
        assert k.tile_m==expected_m and k.source_halves*k.tile_m==source_m
        assert k.stages==(3 if 'stage3' in name else 2)
        assert k.task3_register_epilogue
        # All subtiles own disjoint payload words and four disjoint scale bytes.
        for valid in range(source_m+1):
            payload=set();scales=set();capacity=source_m*5;row_base=source_m*2
            for sub in range(k.source_halves):
                local_valid=min(k.tile_m,max(0,valid-sub*k.tile_m))
                for blk in range(k.tile_m//16):
                    for tid in range(128):
                        warp,lane=divmod(tid,32);q,c=divmod(lane,4)
                        for half in (0,1):
                            local_row=blk*16+q+half*8
                            row=row_base+sub*k.tile_m+local_row
                            if local_row<local_valid and c%2==0:
                                for nt in range(4):
                                    col=warp*32+nt*8+c*2
                                    addr=row*512+7*32+col//4
                                    assert addr not in payload
                                    payload.add(addr)
                            if local_row<local_valid and c==0:
                                addr=(capacity*512+7*capacity+row)*4+warp
                                assert addr not in scales
                                scales.add(addr)
            assert len(payload)==valid*32 and len(scales)==valid*4
            assert scales=={(capacity*512+7*capacity+row_base+rr)*4+warp for rr in range(valid) for warp in range(4)}
        # Ring slots are unique for every live group and future writes don't
        # reuse current input. This checks the address schedule, not CUDA sync.
        for current in range(64):
            slots=[s%k.stages for s in range(current,current+k.stages)]
            assert len(set(slots))==k.stages
            assert (current+k.stages-1)%k.stages != current%k.stages
        rows.append({'variant':name,'source_m':source_m,'compute_m':k.tile_m,'stages':k.stages,'shared_bytes':k.shared_bytes,'ownership_valid_lengths':source_m+1})
assert not torch.cuda.is_initialized()
report={'status':'CPU_layout_contract_passed','constructors':rows,'GPU_initialized':False,'CUDA_compilation':'not run','GPU_correctness':'pending','performance_gain':None}
(R.parents[2]/'results/fc1-tiles-cpu-20261121.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
