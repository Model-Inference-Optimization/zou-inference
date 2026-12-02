# Attention-next independent CPU review — 2026-11-21

Verdict: no blocking correctness or isolation finding in the final `signed_shuffle_subgroup_max_v1` candidate. Ready for the owner's isolated GPU gate; GPU numerical parity and performance remain unmeasured.

Reviewed `/home/zoujiarui/aiinfra/task4/runtime/patches/task4_attention_next` over read-only `ssh vps`. Read source, generated headers, pinned manifest, CPU evidence, gate source, offline compilation logs and SASS. Independently verified every manifest upstream/candidate hash (zero mismatches), reran 14,096 signed reduction property cases in a standalone stdlib-only snippet, and compared the non-target H32 SASS. No candidate file edits, remote writes, torch/CUDA imports, CUDA module loads, GPU execution, benchmarks, process signals or service actions.

## Kernel correctness

- `prepare.py:NEW` first evaluates the identical baseline `__float_as_int(fmaxf(ws00,ws01))` and `__float_as_int(fmaxf(ws10,ws11))`. It then reduces signed `int` values. This matches the signed `atomicMax(int*,int)` reduction domain exactly, including negative, +/-zero, Inf and NaN bit patterns after the unchanged lane-local `fmaxf`. It avoids making the incorrect broader claim that floating-point fmax reassociation preserves arbitrary exceptional bit patterns.
- `gid=lane>>2`, `tid=lane&3`; XOR1 followed by XOR2 modifies only the low two lane bits, so each lane receives exactly the maximum of its four-lane subgroup. `tid==0` submits that maximum to the original `(g,vc,gid)` and `(g,vc,gid+8)` destinations. Final max with the original zero initialization is unchanged. CPU oracle passes all 4,096 edge tuples and 10,000 random int32 warp vectors.
- The specialization is compile-time limited to DSV4, NUM_HEADS=64, BF16 QK, MG2, dual cache. Both H64 masked and fulltile paths instantiate it. Other routes retain the original atomics; independent H32 control SASS is byte-identical between reference and candidate.
- The full-mask shuffles are outside `tid==0` and execute in every active lane of each math warp. The enclosing groups/V chunks are compile-time uniform. Cache routing and per-lane validity only affect values, not shuffle participation. The `tid==0` branch encloses only atomics; every lane reconverges before the unchanged synchronization. No barriers/shared bytes/IO handoffs changed.

## Offline evidence and performance limits

- Both target kernels compile for SM120a using the same reference/candidate flags and direct instantiation declarations. Both remain 168 registers, eight barriers, zero stack/spills. H32 has identical original small spill counts in both builds.
- Candidate SASS has signed `VIMNMX.S32`, XOR1/XOR2 `SHFL.BFLY`, and a per-lane branch around `ATOMS.MAX.S32`, matching the source mechanism.
- Each H64 target has 28 static shared atomic opcodes in both binaries. The gain is the reduction in participating lanes: 7,168 to 1,792 atomic lane operations per 64-entry tile, with contenders per destination falling from32 to8. Static opcode count itself does not demonstrate the dynamic reduction.
- Shuffle opcodes rise from16 to72 per target. This cost, branch/reconvergence and changed instruction scheduling can outweigh atomic savings. CPU evidence does not demonstrate speedup, output parity, or official throughput.

## Factory and source isolation

- The private generated header tree is a single reversible replacement against pinned upstream `prefill_mg.cuh`; all other copied headers match their manifest hashes. Relative quoted includes remain within the private sparse-MLA tree.
- The replacement dispatcher includes private `prefill_launch.cuh` by an absolute quoted path. The cloned JIT spec prepends the private include root, preserves other source entries and compilation/link options, uses a unique candidate JIT identity, and leaves the original spec object intact. Missing/duplicate original dispatchers are rejected.
- `integration.py` has no install/automatic hook. Its imports are stdlib-only until the explicit factory is requested. The candidate remains inactive and has no serving/config activation.

## Future gate safety and coverage

- Default gate execution prints a plan with no torch import. `--execute` requires one explicit physical GPU4/5/6/7, checks it is unused before torch import, refuses occupied devices, never signals anything, restricts output to a fresh path below task4/results, and directs compilation caches under task4. The root still owns serialized scheduling; the busy check is not a cross-process scheduling lock.
- Separate reference/candidate raw module handles and distinct library paths prevent runtime monkeypatch contamination. The gate verifies source hashes before building.
- Same-input byte-exact output/LSE checks, guards, empty rows, holes, poisoned masked tails, two histories, Q/KV ownership changes, sink/no-sink cases, boundary/long history lengths, fresh eager comparison and changed-input CUDA graph replay are appropriate coverage for this max-only change. The forced typed MG_DUAL path plus profiler symbol check covers both masked and fulltile targets.
- Alternating AB/BA CUDA-event samples exclude build/warmup and separately record eager/graph times. These are isolated kernel timings. Promotion still requires task4 AgentX profile screening and official acceptance with pinned workload, output-window throughput, request latency/failure and model correctness evidence.
