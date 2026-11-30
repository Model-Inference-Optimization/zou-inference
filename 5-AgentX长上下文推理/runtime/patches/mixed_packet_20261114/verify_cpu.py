"""CPU policy and actual packet-view roundtrip checks; no CUDA execution."""
from __future__ import annotations
import ast,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from mixed_packet_20261114.policy import mixed_counts
from mixed_packet_20261114.overlay import verify_sources
from packed_fp8_transport_research.fused.packet_layout import PacketLayout,validate_views

def main():
    import torch
    assert not torch.cuda.is_initialized()
    policy=[]
    for counts in [(0,0,0,0),(128,128,128,128),(129,128,128,128),
                   (4096,0,0,1024),(0,0,0,1024),(0,4096,1024,1024),
                   (0,0,1024,7936),(4096,0,1024,256),(0,0,1024,0),
                   (8192,8192,8192,8192),(8193,0,0,0),(-1,1024,0,0)]:
        expected=len(counts)==4 and min(counts)>=0 and max(counts)<=8192 and 513<=sum(counts)<=32768
        assert mixed_counts(counts)==expected
        policy.append({'counts':counts,'selected':expected})
    codec=[]
    for id_bytes in (4,8):
        layout=PacketLayout.make(4096,6,id_bytes)
        for n in (1,17,513,1024,4096):
            packet=torch.zeros((n,layout.row_bytes),dtype=torch.uint8)
            q,s,w,ids=layout.views(packet)
            q.copy_(torch.arange(4096,dtype=torch.int64).remainder(256).to(torch.uint8).expand(n,-1))
            s.copy_(torch.arange(128,dtype=torch.uint8).expand(n,-1))
            values=torch.arange(n*6,dtype=torch.float32).reshape(n,6)/7
            gids=(torch.arange(n*6,dtype=torch.int64).reshape(n,6)*37)%256
            w.copy_(values);ids.copy_(gids)
            validate_views(q,s,w,ids,require_cuda=False)
            assert torch.equal(w,values) and torch.equal(ids.to(torch.int64),gids)
            assert torch.equal(q[0],q[-1]) and torch.equal(s[0],s[-1])
            assert q.untyped_storage().data_ptr()==w.untyped_storage().data_ptr()
            codec.append({'n':n,'id_bytes':id_bytes,'row_bytes':layout.row_bytes,'roundtrip':True})
    for p in HERE.glob('*.py'): ast.parse(p.read_text())
    pins=verify_sources()
    assert not torch.cuda.is_initialized()
    report={'passed':True,'GPU_executed':False,'GPU_initialized':False,'policy':policy,
            'codec':codec,'source_pins':pins,'GPU_qualified':False}
    (HERE/'cpu-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'policy_cases':len(policy),'codec_cases':len(codec),'GPU_initialized':False}),flush=True)
if __name__=='__main__':main()
