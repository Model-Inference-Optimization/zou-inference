# Dense FP8 SM-budget operator screen

CPU preparation only; root owns all GPU launches. This gate never stops services.
Use the pinned task3 Python and an empty PYTHONPATH, no TASK4_RUNTIME bootstrap,
CUDA_VISIBLE_DEVICES=0,1,2,3, four local torchrun ranks and a short isolated TMPDIR.
Choose a new `--output-dir` under this experiment's results directory. Compiler
caches are created there. Rank0 compiles new DeepGEMM cache keys before peers load
them, reducing repeated compilation. No packages/models are installed or changed.

Ten exact regular dense shapes: M80/M160, (N,K)4096/8192,32768/1024,4096/4096,
1536/4096,4096/2048. Batched wo_a is excluded. Actual vLLM per-token-group FP8
quantization and actual block-weight DeepGEMM postprocessing produce UE8M0 inputs;
weights are synthetic, not the model checkpoint. SM188 compares with94,128,160.
The process-global SM setting is restored in try/finally after every API call.
Each process has one host execution thread; no production DBO adapter is installed.

Separate CUDA graphs hold unchanged inputs/weights and one output per SM choice.
Normal/zero/skew inputs change twice after capture. Three repeats, baseline-self,
cross-path and graph/eager comparisons retain relative L2 <=0.03/cosine>=0.999;
zero output must be exact. Input and scale bytes are checked unchanged. The JIT
kernel source provides a compiled SM witness, with template parameter index checked
against the actual pinned header. Shape progress flushes after each compile/case.

CUDA events measure the complete captured GEMM plus split-K reduction, with ABBA
ordering, three samples, and maximum of rank-local measurements. This standalone
screen has no concurrent AG/RS, native DBO threading, full-model qualification or
official tok/s score. Positive raw results require those later checks.

CPU validation: `python3 -B verify_cpu.py`. It blocks GPU imports and tests actual
SM context restoration including exceptions, scope negatives and compiled-witness
parsing. GPU entry: pinned Python `-m torch.distributed.run --standalone
--nproc_per_node=4 gate.py --run-gpu --output-dir <new>`.
