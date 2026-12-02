# Model integration and headroom composition

The candidate is wired into a fresh worker that subclasses
`fulltile_streams_research.extension.Task3PacketFullTileStreamsWorkerExtension`.
The fulltile attention overlay, phase-selected DBO, whole-decode graph overlap,
source packet producer, expert partition and BF16 reduce-scatter remain composed.

Two explicit configurations are available:

| Configuration | Packet global rows | M384/M512 consumer | Service max length |
| --- | --- | --- | --- |
| configs/candidates/packet-phase-fulltile-packet384-k3.env.sh | 128, 256, 384, 512 | Original packet kernel | 132099 |
| configs/candidates/packet-phase-fulltile-regquant-k3.env.sh | 128, 256, 384, 512 | Register-quant candidate | 132099 |

Both configurations source `tail_headroom_20261114/candidate.env.sh`. They retain
the request contract of 131072 prompt tokens plus exactly 1024 output tokens.
The dedicated `tail_headroom_20261114/launch_headroom.sh` supplies the capacity
headroom. The generic shared launcher is untouched.

The first configuration is the transport/control arm. Comparing it with the
second isolates the register-quant consumer. Comparing the existing fulltile +
headroom configuration with the control isolates M384 packet adoption. This
avoids attributing a combined transport and kernel gain to the kernel alone.

## Closure binding

`worker_bootstrap.install()` imports `packet_impl.run_prequant` into its local
`execute` variable. Assigning that module attribute after installation would
leave the original consumer captured by `PacketExperts.apply` and
`warmup_launches`.

The new extension temporarily substitutes a shape router before calling its
superclass. During installation, both methods capture the router through their
shared `run_fields` closure. The module attribute is restored immediately,
including on exceptions. The router calls the new consumer for M384/M512 and
the original consumer for M128/M256.

After installation, `consumer_closure_proof()` checks actual function object
identity through both method closures, verifies the same `run_fields` object,
and verifies the captured `execute`. It also checks that sync and graph packet
selectors both contain M384. Runtime RPC `task3_packet_regquant_status` records
the closure proof, operator qualification, selected rows, headroom capacity,
and Python dispatch counts. Counts explicitly exclude CUDA Graph replays.

## Gate before service startup

No GPU work was performed for this integration. The extension defaults to
refusal unless its explicit mode and environment agree. It requires a completed
`gpu_gate.py` summary via `TASK3_MOE_PACKET_REGQUANT_GATE`, matching core source
hashes and harness hash, the full 119-case actual-QMMA layout evidence, all 36
operator numerical cases, and four M/dtype timing entries. CPU evidence cannot
qualify it. Four-rank and formal model qualification remain false until measured.

Use the wrapper below after the selected operator gate has passed and after the
parent has freed the service GPUs/port. It runs qualification in a separate
CPU-only process before entering the GPU launcher. It defaults to a dry run,
and the downstream launcher refuses occupied GPUs or port 8001.

    bash runtime/patches/moe_fp8_packet_regquant_20261114/launch_after_gate.sh regquant --dry-run
    bash runtime/patches/moe_fp8_packet_regquant_20261114/launch_after_gate.sh regquant --execute

For the original-consumer control, replace `regquant` with `packet384_control`.
For evidence stored under a different result directory, set the absolute
`TASK3_MOE_PACKET_REGQUANT_GATE` path before invoking the wrapper. Never launch
both arms at once.

## Completed CPU verification

`verify_integration_cpu.py` passed in separate fresh processes for candidate and
control. It exercised the real nightly source-pinned FP8/async/packet installers,
the real packet graph installer, and the real FullTileStreams installer, with
CUDA hidden and uninitialized. Candidate apply/warmup captured the new router;
control apply/warmup captured the original packet function. The candidate's
router reached only M384/M512; M128/M256 retained the original function.

Eleven corrupted/incomplete qualification fixtures were rejected. These
fixtures existed only in memory and are not GPU evidence. Missing evidence
blocked both wrapper modes before the launcher. The actual dry-run command
artifacts select the intended worker and `--max-model-len 132099`.

Evidence files:

- `integration-cpu-evidence.json`
- `integration-control-cpu-evidence.json`
- `preflight-cpu-evidence.json`
- `launch-dry-run-regquant.json`
- `launch-dry-run-packet384_control.json`
- `integration-manifest.json` and `integration-freeze.json`

The original kernel `freeze.json` is retained. Integration work did not modify
its 17 pinned core artifacts, the active packet sources, or existing services.
