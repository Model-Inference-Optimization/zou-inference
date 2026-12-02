# Deterministic EP packet operator gate

This is a small, executable correctness gate for a later AgentX performance candidate. It does not start a model service or benchmark the AgentX workload. Run only under root-owned GPU scheduling after physical GPU 0–3 are drained. GPU 4–7 are never addressed.

The package embeds the existing five-file deterministic reentry patch in fresh namespaces: ownership planner, fused map dispatcher, packet consumer, separate FP8 consumer and BF16 mapped consumer. Namespace-only relative-import changes and a fresh source/cache generation preserve the patch semantics. `source-origins.json` records exact source and derived hashes; `native-pins.json` rejects installed math/communication drift before importing CUDA. Nothing modifies task3, installed packages, existing task4 patches, weights, services or repositories.

The actual source-derived class `e15802e622bf8f6441c30d74dd140da552f8082acee8022625f7cc68f154184d` is bound directly into all three custom dynamic modules before any compilation. Native FC1/FC2 remain unchanged for the oracle, whose private cloned function retains the original native dynamic launch even after fused-map dispatcher installation. Compilation records check actual constructed FC1 class identity, deterministic output and register epilogue eligibility. These are runtime witnesses, not just source assertions.

The real four-rank path is source BF16 → native B12X quantize-to-packet → native `GroupCoordinator.all_gatherv` → deterministic expert consumer → native BF16 `reduce_scatterv`. A second real AG of source BF16 and routes verifies payload/scales against native MXFP8 quantization and verifies route bytes unchanged. Native deterministic local oracle consumes exactly dequantized packet bytes/scales, with global-to-local routes mapped to -1 for missing experts. The same prepared weights, router weights, full routes and original `relative_l2 <= 0.03`, `cosine >= 0.999` thresholds apply to each candidate's route tensor, weighted local partial and BF16 RS output.

The default is one bounded global166-row case with per-rank counts `0,7,31,128`, int32 and int64 IDs, two independent lanes, and A/B/A inputs. B sends every valid route to rank0 plus explicit -1/out-of-range slots. Every native and candidate full M×6 route buffer is poisoned with NaN before each call; all nonlocal/invalid slots must become exactly zero. The final A must be byte-exact to the first A. Native oracle and all three candidate paths have separate scratch/route/intermediate arenas. Lane isolation checks compare every actual pointer interval across lanes. The BF16 fused map path uses the real `Experts.apply` method and caller-owned `workspace2`.

Resident expert regions run sequentially on one explicitly selected compute stream with event ordering. No concurrent persistent-grid, actual two-thread DBO or asynchronous communication overlap qualification is claimed. Optional graph mode captures only the actual expert operators; packets, scales, maps and routes remain live and change in place between replays, while AG/RS stay eager. It does not qualify graph collectives.

CPU source checks (no torch import):

```bash
python3 -B gate.py --cpu-check
python3 -B test_cpu.py -v
bash -n run.sh
```

Root-owned initial GPU gate from a newly uploaded package directory:

```bash
bash /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-packet-gate-v1/run.sh \
  /home/zoujiarui/aiinfra/task4/results/ep-packet-gate-v1-UNIQUE \
  --timeout-seconds 900
```

After the first eager gate passes, use a fresh result directory for expanded counts and operator graph qualification:

```bash
bash /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-packet-gate-v1/run.sh \
  /home/zoujiarui/aiinfra/task4/results/ep-packet-gate-v1-graph-UNIQUE \
  --sizes '0,7,31,128;32,32,32,32;48,48,48,48' \
  --operator-graph --timeout-seconds 1800
```

Launch uses an explicit environment whitelist, exact existing runtime Python, torchrun four ranks, private per-rank compiler caches and per-rank redirected stdout/stderr. `rankN.jsonl` preserves every completed check; exceptions retain traceback and real failing packets/maps/outputs/route tensors in `failed-rankN-caseM.pt`. A daemon wall watchdog writes a failure and exits its own rank at the bound, including on collective hangs; torchrun owns peer failure propagation. A source or ABI mismatch fails closed with the exact file/error. Do not bypass checks or silently repair installed files.

Expected memory is a few GiB per GPU plus compiler peaks, far below model-service memory: source synthetic MXFP4 weights are approximately805MiB per rank before extra prepared layouts; default route storage is 7.78MiB per lane/path, four independent paths across two lanes (~62.3MiB), with additional source/pack/intermediate/snapshots and compiler scratch. No model checkpoint is loaded. Expect minutes dominated by first-time CuTe compilation; 900s initial and1800s extended are hard bounds, not a runtime promise.

Remaining GPU work: current compiler acceptance of all fresh classes/custom-op bindings, exact same-quantization native local numerical agreement, int64 strided packet ABI, source zero-count collectives, invalid/nonlocal all-zero slots, live-input graph replay and all four rank receipts. This package deliberately does not allocate or qualify max global34304 rows: two route buffers alone then cost3.14GiB per GPU, and service memory must be reprofiled separately. Passing this small gate does not establish whole-model correctness, output quality, DBO overlap, memory fit, or formal1200s AgentX score.
