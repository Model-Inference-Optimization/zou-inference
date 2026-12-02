"""Independent CPU contract review; stdlib only, never imports CUDA/torch.
The FP8 example isolates the production per-64-key weight normalization rule;
it is not a full sparse-attention kernel emulator or a GPU correctness result.
"""
import hashlib,itertools,json,math,random,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TASK4=ROOT.parents[2]

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def add(x,y):return f32(f32(x)+f32(y))
def mul(x,y):return f32(f32(x)*f32(y))
def div(x,y):return f32(f32(x)/f32(y))

def decode_e4m3(code):
    sign=-1 if code&128 else 1
    e=(code>>3)&15;m=code&7
    return sign*(m*2.0**-9 if e==0 else (1+m/8)*2.0**(e-7))
FP8=[(decode_e4m3(i),i)for i in range(256)if (i&127)!=127]
def q8(x):
    x=max(-448.,min(448.,f32(x)))
    # E4M3FN conversion: nearest, ties to even significand LSB.
    return min(FP8,key=lambda z:(abs(z[0]-x),z[1]&1,z[1]))[0]

def local_union(scores,chunk,k):
    cand=[];discard=[]
    for base in range(0,len(scores),chunk):
        ranked=sorted(range(base,min(base+chunk,len(scores))),key=lambda i:(-scores[i],i))
        cand.extend(ranked[:k])
        discard.append(scores[ranked[k]]if len(ranked)>k else -math.inf)
    selected=sorted(cand,key=lambda i:(-scores[i],i))[:k]
    threshold=min(scores[i]for i in selected)
    total=sum(scores[i]>=threshold for i in cand)
    bad=any(x>=threshold for x in discard)or total!=k or not math.isfinite(threshold)
    return selected,bad

def main():
    result={'scope':'CPU only; no torch/CUDA import, kernel execution, or performance claim'}
    cover=0
    for start,length,chunk in itertools.product([0,1,2,3,17,127,128,129,4095],
            [0,1,17,511,512,513,2047,2048,2049,4093,4096,4097,8193],[2048,4096]):
        width=max(1,length);splits=(width+3+chunk-1)//chunk
        base=start//4*4
        ids=[key-start for key in range(base,base+splits*chunk)if start<=key<start+length]
        assert ids==list(range(length));cover+=1
    result['aligned_relative_id_coverage_cases']=cover
    result['short_rows_original_contract']='length<=512: original sampler shortcut and v2 both [0..length-1,-1...]'
    exhaustive=flagged=0
    # Exhaustive independent miniature of the local-discard witness theorem.
    for length in range(3,9):
        for scores in itertools.product(range(3),repeat=length):
            out,bad=local_union(scores,4,2)
            ref=sorted(range(length),key=lambda i:(-scores[i],i))[:2]
            boundary=scores[ref[-1]]
            ambiguous=sum(x>=boundary for x in scores)>2
            assert bad==ambiguous
            if not bad:assert set(out)==set(ref)
            exhaustive+=1;flagged+=bad
    result['miniature_exhaustive_cases']=exhaustive
    result['miniature_boundary_fallback_cases']=flagged
    random.seed(731);full=0
    for length,chunk in itertools.product([513,2049,8195,12291],[2048,4096]):
        scores=random.sample(range(length*100),length)
        out,bad=local_union(scores,chunk,512)
        ref=sorted(range(length),key=lambda i:(-scores[i],i))[:512]
        assert not bad and set(out)==set(ref);full+=1
    result['top512_unique_membership_cases']=full
    # Too-small max_width is not detected by the actual current witness.
    start=3;length=8192;claimed=4093;chunk=4096
    splits=(claimed+3+chunk-1)//chunk;covered=(start//4*4+splits*chunk)-start
    visible_scores=list(range(1,length+1))
    out,bad=local_union(visible_scores[:covered],chunk,512)
    true=set(range(length-512,length))
    assert not bad and set(out)!=true
    result['underclaimed_width_counterexample']={'start':start,'end':start+length,'max_width':claimed,
      'covered_visible_keys':covered,'true_visible_keys':length,'current_witness_flags':bad,
      'returned_relative_id_range':[min(out),max(out)],'true_top512_relative_range':[min(true),max(true)]}
    # Equal indexer scores can select different values even in real arithmetic.
    result['cutoff_tie_attention_counterexample']={'indexer_scores':[0,0,0],
      'attention_logits':[0,0,0],'values':[0,2,4],'k':2,
      'two_legal_indexer_sets':[[0,1],[1,2]],'attention_outputs':[1,3]}
    # All 512 members are fixed (can have distinct, above-cutoff indexer scores).
    # q=0 gives p=1; raw V is +/-1, all exactly representable in E4M3.
    # vscale in {1,2^-19} is valid even for UE8M0. Large values cancel per tile.
    # Scale=tile_max(p*vscale)/448. Two-pass residual is tested as well.
    vs=[1.]*256+[2.**-19]*256
    raw=[1. if i%2==0 else -1. for i in range(256)]+[1.]*256
    grouped=list(range(512))
    interleaved=[]
    for b in range(8):interleaved+=list(range(b*32,(b+1)*32))+list(range(256+b*32,256+(b+1)*32))
    def tiled(order,passes):
        acc=0.
        for off in range(0,len(order),64):
            ids=order[off:off+64]
            scale=div(max(1e-10,max(vs[i]for i in ids)),448.)
            inv=div(1.,scale)
            # Production accumulates each pass before multiplying its scale.
            for pas in range(passes):
                dot=0.
                for i in ids:
                    normalized=mul(vs[i],inv)
                    high=q8(normalized)
                    byte=high if pas==0 else q8(f32(normalized-high))
                    dot=add(dot,mul(byte,raw[i]))
                acc=add(acc,mul(dot,scale))
        return div(acc,512.)
    examples={}
    for passes in [1,2]:
        a,b=tiled(grouped,passes),tiled(interleaved,passes)
        assert set(grouped)==set(interleaved)and a!=b and a>0 and b==0
        examples[str(passes)+'_passes']={'grouped_output':a,'interleaved_output':b}
    result['same_membership_different_per64_fp8_weight_groups']=examples
    # Independent FP32 illustration, not a claim about the kernel reduction tree.
    def summed(items):
        s=0.
        for x in items:s=add(s,x)
        return s
    a,b=summed([1e8,1,-1e8,1]),summed([1e8,-1e8,1,1])
    assert a!=b
    result['float32_order_illustration']={'first':a,'permutation':b}
    # Live tensor-storage lower bound: values, ids, discarded, exceptions,
    # selected, output, zero, lengths, flags. Excludes allocator/host/gather/fallback.
    rows,width,chunk=1024,65536,4096;splits=(width+3+chunk-1)//chunk
    fullbytes=rows*(4104*splits+4108)
    reported=rows*splits*512*8
    result['workspace_storage_example']={'rows':rows,'max_width':width,'chunk':chunk,'splits':splits,
      'values_ids_bytes_only':reported,'all_nonfallback_explicit_tensor_bytes':fullbytes,
      'all_nonfallback_formula':'rows*(4104*splits+4108)',
      'fallback_adds':'dense reference scratch + 10520*bad_rows bytes of explicit selected input/output tensors; allocator/internal workspace excluded'}
    manifest=json.loads((TASK4/'runtime/patches/task4_indexer_streaming_v2/manifest.json').read_text())
    drift=[]
    for name,want in manifest['sources'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=want:drift.append(name)
    assert not drift
    result['frozen_v2_sources_unchanged']=True
    result['passed']=True
    (ROOT/'cpu-review-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
