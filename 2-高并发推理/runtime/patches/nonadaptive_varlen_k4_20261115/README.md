# Nonadaptive variable-query target FULL graphs — be47189f3

Status: CPU and launch dry-run qualified; CUDA correctness, capture completion, and fixed-contract formal throughput remain to be validated by the parent task. No GPU probe, service action, dependency installation, or installed-source write was performed here.

## Evidence motivating the change

The current headroom+register-quant+packet384+FullTile formal run reached 1970.623 aggregate output tokens/s. The tail diagnosis in results/controllers/headroom-tail-20261113T220534Z/analysis.json observed one target graph and seven eager target steps among eight sampled steps. Examples include generation 9(34), 8(31), 7(26), and 5(17); capacity headroom therefore did not restore uniform-four decode.

## Implementation

The installer uses native token-keyed FULL graph descriptors with a maximum query length of 5, including the 20 native token buckets through 160. It patches only ModelCudaGraphManager, leaving the actual DSpark/DFlash fixed-K4 query graph manager unchanged.

The SM120 indexer selects the existing device-query-start-loc metadata kernel and existing flattened next_n=1 paged MQA kernel. Its nonadaptive variable-query captures also fix write_max_decode_len=5 and decode_is_uniform=False. This is necessary because a graph captured with many one-token dummy requests can later replay fewer requests containing four query tokens. The reviewed persistent zero-query metadata branch is composed for DBO padding.

The runner propagates the selected graph descriptor's maximum query length into InputBatch without changing scheduled lengths, query-start-loc, logits indices, rejection sampling, scheduler capacity, or output stopping. Capture checks the real attention groups through native get_varlen_cudagraph_unsupported_backend; unsupported backends fail before capture.

Native adaptive verification stays off. Native DBO thresholds stay 256/256 and pure decode stays whole. Installation rejects late model/metadata installation, source drift, unexpected runtime wrappers, incompatible parallel/model/speculative configuration, missing EP adapter, or missing reviewed sparse zero-query overlay.

## Independent composition

Call after the existing FullTileStreams/packet worker initialization, before model loading:

    from nonadaptive_varlen_k4_20261115.overlay import install
    state = install(worker)

This function does not require the register-quant extension. The included extension.py and standalone launch.sh compose the currently qualified register-quant variant only as a ready-to-launch example. The parent can use its original packet/FullTileStreams base and invoke install(worker) directly.

With the mixed-prefill policy:

    from mixed_consensus_20261114.overlay import install_worker
    install_worker(worker)
    from nonadaptive_varlen_k4_20261115.overlay import install
    install(worker)

Either installer order is valid: mixed consensus replaces only dp_utils.sync_cudagraph_and_dp_padding; this candidate replaces graph/indexer/input methods. Both require the same reviewed zero_query_nightly sparse correction. Mixed consensus additionally requires explicit TASK3_MIXED_DBO_CONSENSUS=1. Both installers remain fresh-worker operations.

## CPU validation

Run from task3, with CUDA_VISIBLE_DEVICES empty:

    runtime/venvs/vllm-nightly-be47189f3/bin/python -I runtime/patches/nonadaptive_varlen_k4_20261115/verify_cpu.py
    runtime/venvs/vllm-nightly-be47189f3/bin/python -I runtime/patches/nonadaptive_varlen_k4_20261115/verify_composition_cpu.py

Evidence:
- cpu-evidence.json: 1616 actual native catalogue/dispatch cases; 24 native DP rank cases; 96 actual modified indexer build executions using the actual Triton metadata kernel bodies in a CPU pointer/load/store interpreter; persistent-zero-query and one-token-capture/four-token-replay bounds checked.
- composition-cpu-evidence.json: 272 actual mixed-consensus/native-dispatch rank cases, including tail shapes, three-prefill/one-decode, unbalanced mixed batches, and empty-rank cases. Four late-installation states rejected; actual model ownership predicate confirms local unsharded query rows.
- source-pins.json and composition-source-pins.json pin reviewed runtime/helper code.
- launch-dry-run.json records service_started=false and gpu_probe=false.
- qualification-manifest.json hashes the delivered files.

These CPU tests validate control flow, catalogue/consensus decisions, metadata ownership/causal lengths, persistent buffers, and shape bounds. They do not validate compiled GPU code or CUDA replay numerical equivalence.

## Standalone launch

    bash runtime/patches/nonadaptive_varlen_k4_20261115/launch.sh --dry-run
    bash runtime/patches/nonadaptive_varlen_k4_20261115/launch.sh --execute

Only the parent may run --execute in this task. The launcher uses the existing headroom launch script and its GPU4–7/port availability checks. The candidate defaults register-quant qualification to the completed retry gate, not the incomplete first-gate directory. The fixed workload remains 131072 prompt tokens (126976 cached + 4096 new), 1024 output, 256 successful requests, 128 concurrency.

## Parent acceptance

Complete a fresh capture and query task3_nonadaptive_varlen_status when exposed by the combined extension: target managers should report varlen_decode=true and descriptors with query bound 5, uniform=None, ubatches=1. Compare eager and graph outputs on query distributions changing within the same bucket, including 1/2/3/4 query lengths and padding. Preserve failed logs. Then run the unchanged formal benchmark, validate all 256 requests and cache accounting, and capture a tail sample to verify target graph replay under the previously eager shapes. Do not claim a performance gain from CPU dispatch evidence.

## Startup alias correction

The first structural service exited before model load because sitecustomize installs zero_query_nightly.py as task3_sparse_zero_nightly, while the initial guard imported the same file as dbo_varlen_research.zero_query_nightly. The resulting distinct function identities failed the guard despite the reviewed patch being installed. The correction validates the already-installed alias against its pinned real source path, source hash, _installed flag, function globals, exact class binding, and the preserved original native dispatcher. FullTileStreams does not wrap this dispatcher. verify_zero_query_identity_cpu.py reproduces duplicate import identity and verifies four invalid binding states are rejected. Failed source/qualification are retained in evidence-before-alias-fix.
