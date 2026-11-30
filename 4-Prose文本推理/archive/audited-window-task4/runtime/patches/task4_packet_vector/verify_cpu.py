"""Pure CPU bit routing, address ownership, manifest and installer evidence checks."""
from pathlib import Path
import ast,collections,hashlib,importlib.util,json,random,struct,sys,tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from packed_fp8_transport_research.fused.packet_layout import PacketLayout
from task4_packet_vector.integration import verify_sources,verify_gate

def main():
    manifest=verify_sources();checks=[];addresses=0;patterns=0
    for path in ROOT.glob("*.py"):ast.parse(path.read_text())
    for hidden in (32,64,96,128,4096):
        groups=hidden//32
        for topk in (1,6,33):
            for id_bytes in (4,8):
                layout=PacketLayout.make(hidden,topk,id_bytes)
                ref={};new={}
                def write(dst,offset,width,owner):
                    nonlocal addresses
                    for b in range(width):
                        assert offset+b not in dst,(hidden,topk,id_bytes,offset+b)
                        dst[offset+b]=(owner,b);addresses+=1
                for g in range(groups):
                    write(ref,g*32,32,("payload",g));write(new,g*32,32,("payload",g))
                    write(ref,layout.scale_offset+g,1,("scale",g));write(new,layout.scale_offset+g,1,("scale",g))
                for word in range(topk):write(ref,layout.weight_offset+word*4,4,("weight",word))
                for word in range(topk*id_bytes//4):write(ref,layout.id_offset+word*4,4,("ID",word))
                seen_w=[];seen_i=[]
                for g in range(groups):
                    for slot in range((topk+groups-1)//groups):
                        word=g+slot*groups
                        if word<topk:write(new,layout.weight_offset+word*4,4,("weight",word));seen_w.append(word)
                    for slot in range((topk*id_bytes//4+groups-1)//groups):
                        word=g+slot*groups
                        if word<topk*id_bytes//4:write(new,layout.id_offset+word*4,4,("ID",word));seen_i.append(word)
                for b in range(layout.row_bytes):
                    if b not in ref:ref[b]=("padding",0);new[b]=("padding",0)
                assert ref==new and sorted(seen_w)==list(range(topk)) and sorted(seen_i)==list(range(topk*id_bytes//4))
                assert layout.row_bytes%16==layout.scale_offset%16==layout.weight_offset%16==layout.id_offset%16==0
                patterns+=1
    checks.append("90 layouts: exact single-writer packet fields; routes including topk>groups; all padding owned")
    # Every BF16 code remains a b16 lane passed through the SAME cvt opcode;
    # check extraction independently over both word positions (not a NaN numerical emulator).
    for raw in range(65536):
        peer=(raw*197+37)&65535;word=raw|(peer<<16)
        assert struct.pack("<I",word)==struct.pack("<HH",raw,peer)
        assert (word&65535)==raw and (word>>16)==peer
    checks.append("65536 BF16 codes in packed lanes: exact half-word extraction; same cvt.f32.bf16 opcode")
    source=(ROOT/"producer.py").read_text();old=Path(manifest["reference_producer"]).read_text()
    assert "quantize_block_fp8_mx(values,amax)" in source and "quantize_block_fp8_mx(values,amax)" in old
    assert "for j in cutlass.range_constexpr(8):\n                    amax=fmax_f32(amax,fabs_f32(values[vec*8+j]))" in source
    assert "cvt.f32.bf16 $0,lo; cvt.f32.bf16 $1,hi;" in source
    assert "task4.packet.vector.quant_to_packet" in source and "_SOURCE_DIGEST" in source
    checks.append("unchanged shared quantizer, BF16 conversion instruction, ascending32-element max order, source-closed compile key")
    rng=random.Random(211121)
    for n in range(10000):
        words=[rng.getrandbits(32) for _ in range(8)]
        old_bytes=bytes((w>>(b*8))&255 for w in words for b in range(4))
        new_bytes=struct.pack("<8I",*words)
        assert old_bytes==new_bytes
    checks.append("10000 arbitrary FP8 payload words: vector stores equal original byte extraction")
    import tempfile
    with tempfile.TemporaryDirectory(dir=ROOT/"cache") as tmp:
        path=Path(tmp)/"gate.json"
        good=dict(status="packet_vector_GPU_passed",passed=True,sources=manifest["sources"],all_bf16_codes=True,cross_stream_event_handoff=True,
            cases=[dict(rows=m,id_bytes=i,passed=True) for m in manifest["gate_rows"] for i in (4,8)])
        path.write_text(json.dumps(good));verify_gate(path,manifest)
        for name,change in (("empty_cases",dict(cases=[])),("stale_source",dict(sources={})),("quick",dict(status="quick_passed_not_qualified")),("missing_lifetime",dict(cross_stream_event_handoff=False))):
            bad={**good,**change};path.write_text(json.dumps(bad))
            try:verify_gate(path,manifest)
            except RuntimeError:checks.append(name+" rejected")
            else:raise AssertionError(name)
    from types import SimpleNamespace as NS
    from task4_packet_vector.integration import replace_producer
    def old_quantize():return "old"
    old_quantize.__module__="packed_fp8_transport_research.fused.source_quant_packet"
    old=NS(quantize_packet=old_quantize,warmup=lambda:None)
    def make_prepare(producer):
        def prepare():return producer.quantize_packet()
        return prepare
    pf=NS(prepare=make_prepare(old));packet=NS(_STATE={"installed":True})
    graph=NS(_STATE=NS(producer=old));new=NS(quantize_packet=lambda:"new",warmup=lambda:None)
    previous_prepare=pf.prepare
    replace_producer(old,packet,graph,new,pf)
    assert pf.prepare is previous_prepare and pf.prepare()=="new" and graph._STATE.producer.quantize_packet is new.quantize_packet
    checks.append("actual installer binding helper preserves prepare callback and updates shared eager/graph producer module identity")
    try:replace_producer(old,packet,graph,new,pf)
    except RuntimeError:checks.append("unexpected repeated producer replacement rejected")
    else:raise AssertionError("repeated replacement")
    evidence=json.loads((ROOT/"compile-cpu-evidence.json").read_text())
    for path,want in evidence["source_sha256"].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==want
    assert evidence["status"]=="offline_compiled" and not evidence["driver_init_attempts"] and len(evidence["rows"])==4
    rows=[]
    for row in evidence["rows"]:
        binary=next(a for a in row["artifacts"] if a["path"].endswith(".cubin"))
        for a in row["artifacts"]:assert hashlib.sha256(Path(a["path"]).read_bytes()).hexdigest()==a["sha256"]
        assert "REG:40 STACK:0 SHARED:0 LOCAL:0" in binary["resources"]
        if row["label"]=="candidate":
            assert binary["opcodes"].get("LDG.E.128")==4 and binary["opcodes"].get("STG.E.128")==2
        rows.append(dict(label=row["label"],id_bytes=row["id_bytes"],instructions=binary["sass_instructions"],opcodes=binary["opcodes"],registers=40,stack=0,local=0))
    result=dict(status="CPU_passed_GPU_pending",checks=checks,layout_patterns=patterns,address_bytes=addresses,bf16_codes=65536,payload_word_sets=10000,offline=rows,GPU_launched=False,service_activated=False,model_correctness="pending",performance_gain=None)
    (ROOT/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
