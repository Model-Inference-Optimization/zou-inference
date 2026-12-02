# Ordinary M16 full-intermediate FC2 candidate

Inactive CPU-prepared experiment. GPU correctness and full-model quality remain unqualified.
Only planned global rows256/320, E64 H4096 I2048 topk6, SiLU plain W4A8_MX,
N256 repacked original weights, nondeterministic output, selected TP1 DP4 EP4 K4.
Everything unsupported calls the original selected packet execute function.

Fresh-worker extension: `c64_m16_split.extension.M16SplitWorkerExtension`.
Explicit env `SYN_C64_M16_SPLIT=1`. The extension initializes the selected parent
first, then replaces only its reviewed packet execute closure before model load.
No installed package source or weight is changed. Do not activate in a live service.
No production activation until standalone numerical and model gates pass.

The private dense predicate selects actual native shared input generation for the
candidate rows. Producer stores prequantized input once per source token;
FC1 gathers real token_map into the original sourceM16 register-quant kernel.
Full MXFP8 intermediate/UE8M0 workspace is already reserved by native W4A8 plan.
The private launcher asserts its full extent. Full-K native sourceM16 FC2 performs
one scatter after all I2048. Original partial-slice BF16 addition order changes:
this is not a byte-exact final-output claim and not an accuracy-qualified change.

Distinct custom-op namespace and source digest in explicit compiled key isolate
all candidate frontend/nested phases. Pinned native preparation carriers remain
native; existing selected packet warmup explicitly resolves the private chain
before graph capture. Candidate selection must be witnessed at compile/runtime,
not inferred from a successful fallback. Startup/RPC counters count Python calls,
not graph replays. Current ready evidence covers CPU only.

Run `verify_cpu.py` with stdlib Python and clean PYTHONPATH. It imports no torch,
CUDA, CuTe, B12X or vLLM and executes extracted actual constructor/launcher planning
nodes using CPU fixture phase classes. Real GPU gate instructions are GATE.md.
