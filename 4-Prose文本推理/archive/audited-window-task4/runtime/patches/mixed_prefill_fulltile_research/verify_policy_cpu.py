from dataclasses import replace
from policy import PrefillContract, fulltile_eligible
c=PrefillContract(4,128,512,(4096,4096),(131072,131072),8192)
cases=[("long_c4a",c,True),
("tail",replace(c,query_lens=(4096,17),seq_lens=(131072,126993),query_rows=4113),True),
("short",replace(c,seq_lens=(4096,131072)),False),
("c128a",replace(c,compress_ratio=128),False),
("swaonly",replace(c,compress_ratio=1),False),
("padded",replace(c,padded=True),False),
("mismatched_rows",replace(c,query_rows=8200),False),
("unknown_lengths",replace(c,exact_prefill_lengths=False),False),
("replay",replace(c,bounded_replay=True),False),
("image",replace(c,image_visibility=True),False),
("noncausal",replace(c,causal=False),False),
("empty",replace(c,query_lens=(),seq_lens=(),query_rows=0),False),
("zero_req",replace(c,query_lens=(8192,0),query_rows=8192),False),
("nonaligned_width",replace(c,topk=513),False),
("other_cache",replace(c,packed_fp8_dsv4=False),False)]
for name,x,want in cases:
    got=fulltile_eligible(x)
    assert got==want,(name,got,want)
print({"cases":len(cases),"passed":True,"GPU_actions":False})
