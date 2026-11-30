# Materialized FC1 register quantization

Isolated task3 candidate for the **materialized** W4A8 FC1 path, distinct from the earlier monolithic/fused M16 register-quant candidate. No service, model, installed package or other task has been changed.

The 20261115T021812Z second-wave trace records 344 materialized FC1 calls (~248 ms summed) on rank 0. This is diagnostic sampled time, not an end-to-end score. M16 mapped and fused packet kernel changes do not automatically cover this path.

The original FC1 already assigns contiguous N32 blocks to each warp, but stores BF16 activated values in shared memory, synchronizes, and lets one thread per row read and quantize all four K32 blocks. The candidate retains the GEMM mainloop and activation arithmetic, rounds to BF16 in registers, reduces the K32 maximum across each four-lane quad, and writes native E4M3 payloads and UE8M0 scale bytes directly into the original global intermediate layout. It removes two epilogue CTA barriers and 8 KiB (compute M16) or 32 KiB (compute M64) of shared traffic per full N128 task. The cp.async drain and synchronization before epilogue are retained. FC2, routing and weights are unchanged.

Target: SiLU plain MXFP4 with source tiles 16, 64 or 128, non-deterministic output, no trellis/N64. Other existing specializations retain the unmodified original epilogue. Source tile 128 still computes two M64 chunks. Swiglu clipping, if configured, retains the original activation helper.

CPU verification: 1230 exact payload/scale cases, 212 store-ownership and tail-layout cases, real kernel/launcher constructors, converged shuffles, source-identical FC1 mainloop. CUDA stayed hidden and uninitialized. These do not establish actual GPU correctness or performance.

`gpu_gate.py` is a standalone real-FC1 A/B, using valid synthetic native packed weights, H4096/I2048, source tile 16/64/128. It demands exact entire intermediate bytes, tail and guard preservation, and dynamic graph replay equality. It times alternating original/candidate graph replays. It refuses a busy GPU, never starts/stops services, and does not load model weights. An 8-expert smoke gate is useful before the default 64-expert operator gate. Full-model integration and the task3 formal C128 workload are separate, still pending.

Run the commands in `next-gpu-gate.txt` only when the main controller has selected an idle allowed GPU. All implementation and evidence stay in task3.

`integration.install_factory()` is explicit and not executed on import. It is intended for a fresh worker before model construction/CUDA initialization and replaces only exact original factory identities inside task3. No live-service activation or accepted full-model result exists yet.

The integration wrapper gives any frontend using the candidate phase1 a distinct explicit compile spec containing a digest of generated sources; this is necessary because B12X explicit-spec in-memory keys otherwise ignore the nested kernel replacement. The standalone gate also uses separate reference/candidate specs and the same O2 compilation option as the current packet service. No shared cache directories are removed.
