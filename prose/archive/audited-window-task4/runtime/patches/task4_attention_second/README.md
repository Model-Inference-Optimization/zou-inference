# Inactive native transposed PV B candidate

Targets DSV4/H64/BF16-QK/MG2/dual cache, masked and fulltile. Changes only PV
B-byte operand loading in paired head-group MMA. Original atomics are retained.
No dependency edits, service hooks or automatic install; explicit private JIT
factory and independent future GPU gate only.

One native SM120 `ldmatrix.m16n16.x2.trans.b8` replaces8 scalar shared reads
and6 PRMT instructions per B pair. Raw registers v0/v2 serve dimensions low8;
v1/v3 serve high8. CUTLASS applies an additional byte unpack for its separate
copy convention; this candidate does not. `verify_cpu.py` inverts pinned
CUTLASS Src/Dst layouts and undoes that unpack to prove all28,672 consumed
byte addresses equal original D2, including both K halves. No arithmetic,
scale conversion, global gather, cache ABI, CTA barrier or shared size changes.

CPU checks and offline SM120a compilation passed; H64 stays168 registers,
8 barriers,zero stack/spills. Target SASS replaces112 scalar LDS sites and
81 PRMT sites with14 native matrix loads. H32 control SASS is identical.
These are static compiler observations; no speedup or GPU parity is claimed.

Run `python3 verify_cpu.py`, `python3 verify_gate_cpu.py`, and
`python3 compile_cpu.py` for CPU-only checks. `gate_gpu.py` defaults to a plan.
Only the root GPU owner may execute it after serialized scheduling on one
unused physical GPU4/5/6/7. It compares original and candidate raw modules,
exact output/LSE bytes, guards, history isolation and changed graph inputs.

Research snapshots are preserved under research/ and are not activated.
The earlier guarded integer-K conversion expanded code and was rejected.
A temporary row permutation was rejected by the exact layout oracle; final
native B source uses consecutive rows and no shuffle/remap.
