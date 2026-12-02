# Exact vector packet producer (CPU prepared, GPU pending)

Independent candidate; no live or shared source changed. The existing fused source quantizer already avoids standalone payload/scale and post-quant pack kernels. This patch instead removes scalar memory instructions and the single-thread routing byte-copy chain: four aligned BF16 128-bit loads, the same `cvt.f32.bf16`, the same ascending 32-value max and native MXFP8 intrinsic, two aligned payload 128-bit stores, and routing fields copied as exact u32 by multiple group threads. Packet bytes, padding, row order, IDs and weight/scales arithmetic stay unchanged. It changes no collectives, stream scheduling, receipt/event ownership, persistent buffer policy or BF16 reduce-scatter.

Actual CuTe offline sm120a compilation traps cuInit and torch CUDA calls. Final reference/candidate SASS counts are 376/232 for int32 IDs and 416/224 for int64 IDs; all four use 40 registers, zero local/stack/shared. Candidate has four LDG.128, two STG.128 and two static route LDG/STG instructions. These are static instructions, not an elapsed-time claim.

`verify_cpu.py` passes 90 packet-layout ownership/address patterns including topk larger than groups, all 65536 BF16 lane codes as bit routing, 10000 arbitrary payload word sets, source/artifact hashes, actual installer binding helper and stale/incomplete GPU evidence rejection. It does not emulate GPU floating-point conversion; GPU byte parity is pending.

Old diagnostic trace evidence is in trace-evidence.json. Producer medians are usually around 7 us; DP1 AgentX has much higher tails. Source analysis does not attribute those tails to this quantizer or convert collective-only time into network bandwidth or overlap opportunity.

Root-only isolated GPU gate, after GPU4 is free:

    TASK4_RUNTIME=0 CUDA_VISIBLE_DEVICES=4 PYTHONDONTWRITEBYTECODE=1 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task4/runtime/patches/task4_packet_vector/gate_gpu.py --run-gpu --gpu 4 --output /home/zoujiarui/aiinfra/task4/results/packet-vector-UNIQUE_UTC

The full gate checks 22 row/ID cases up to8576, all65536 BF16 codes including NaN/Inf, packet and route byte equality, guards, three changed-input graph replays, separate preallocated kernel timings in alternating order, and actual reviewed eager receipt/event handoff across two streams with reverse receives. `--quick` is explicitly unqualified. No collective/model claim follows from this gate.

Optional root four-rank chain gate, only after GPUs4–7 free:

    TASK4_RUNTIME=0 CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONDONTWRITEBYTECODE=1 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/torchrun --standalone --nproc-per-node=4 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_packet_vector/chain_gpu.py --run-gpu --output-dir /home/zoujiarui/aiinfra/task4/runtime/patches/task4_packet_vector/chain-UNIQUE_UTC

This adapts the existing balanced K4 project gate to the vector producer: native quant/transport oracle, real B12X and BF16 RS, int32/int64, ragged/idle ranks, lane isolation, changed-input same-stream capture. Existing project numerical limits remain3% L2/cosine0.999 and it still requires noise review; it is not byte-exact end-to-end output or native DBO/graph-overlap qualification.

For a future fresh candidate only, use `task4_packet_vector.extension.PacketVectorWorkerExtension`, `TASK4_PACKET_VECTOR=1`, and `TASK4_PACKET_VECTOR_GATE` pointing to the complete successful single-GPU gate. The installer requires pre-model worker plus existing packet/graph composition and complete manifest closure. It replaces functions on the producer module retained by eager/mixed/graph closures; callback identities and events remain installed. No hot switching or automatic activation. Root must refresh candidate fingerprints, verify four ranks and model functionality, then measure the official workload. Neither GPU gate nor service activation has been run by this agent.
