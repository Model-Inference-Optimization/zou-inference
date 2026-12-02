# Future full-frontend FC2 coverage gate

This is an inactive, source-pinned harness for the two actual omitted decorated frontends:
task3_fusion_impl._DynamicMoEW4A8Launch and task3_fp8_impl._DynamicMoEW4A8Launch.
It calls complete fusion_entry.run and original task3_fp8_impl.run_prequant through the reviewed entry wrapper. No AST-extracted or stand-in GPU launch is used.

Default plan mode imports only the Python standard library, validates source hashes and frozen package inventories, and emits CPU_plan_only / GPU_used=false. No GPU result or pass file exists until explicit execution.

The future parent serializes four fresh child processes (current/next for each origin), with independent compiler caches. Both arms retain the register-quant parent plus paired_compact_a FC1 installer; the current loader rejects the two missing aliases and keeps native FC2, while the next loader qualifies their candidate phase2. Inputs and weight bytes are independently deterministic and their hashes must match across arms.

The full matrix is E256/localE64 H4096 I2048 topk6; rows128,257,512,1137,4288,8576; IDs32/64; identity and nontrivial one-to-one ownership maps; random, nonlocal-only, invalid-global, skew-one, ragged-expert-tail, zero-input and zero-route cases. Four analytic zero cases must be exactly zero. Other full outputs retain relative_l2<=0.03, cosine>=0.999 and finite=true. Thresholds are fixed.

Inputs, route IDs/weights, ownership maps, raw weights/scales, scratch and output have guard storage; read-only inputs are checked for mutation. Changed-input graphs mutate activations, routes, IDs and ownership without recapture and compare to same-input eager. Two private full binding/scratch/output/input sets run on independent streams with event handoff.

A compile probe records origin, actual sourceM, external/repacked flags and completed full frontend launch submissions. This is separate from a short real CUDA profiler capture per row/ID combination, which must contain phase2 kernel events. The unique compile cache must contain retained FC1 and next-FC2 namespace closures. Factory/compile counts alone never qualify runtime FC2.

Plan:

    /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_frontend_gate_next/gate.py

Later execution, only after the parent has stopped the exact owned model service and completed all active official work:

    CUDA_VISIBLE_DEVICES=4 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_frontend_gate_next/gate.py --execute --output /home/zoujiarui/aiinfra/task4/results/fc2-full-frontend-FRESH_ID --idle-receipt /home/zoujiarui/aiinfra/task4/results/EXACT_IDLE_RECEIPT.json

Run it inside task4-codex.slice with inherited taskset96-191 and the established half-machine CPU/RAM envelope. Output must be a new child directory. CUDA visibility must be exactly4. The parent checks GPU4-7 are empty and model port8001 is closed before every child.

The separately written idle receipt must be no more than120 seconds old at startup and contain checked_epoch, gpu_ids[4,5,6,7], evidence references, and true observed_job_inventory_clear, all_saved_control_receipts_reconciled, no_local_benchmark_controller, scheduler_drained, model_service_stopped. It records practical bounded observed-job clearance, never global inventory proof. The harness consumes this parent evidence; it does not cancel jobs, stop services, or ask for new permission.

CPU tests:

    PYTHONDONTWRITEBYTECODE=1 python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_frontend_gate_next/test_cpu.py

Run substantive CPU tests in task4-codex.slice CPU96-191. The harness was implemented CPU-only. Future execution may reveal unsupported genuine frontend specialization or compiler/profiler behavior; it fails closed and preserves all partial evidence. Requested runtime sourceM is not forced by patching the launcher or planner; observed sourceM is reported exactly. If any requested row uses no actual external FC2, the run fails as an explicit coverage gap.

Known qualification boundary: this gate compares isolated full frontends on one GPU using synthetic official-format weights. It does not establish model quality, collective behavior, four-worker composition, performance gain or an official SOTA score. Fresh-model composition, long-history/soak and all complete official profiles remain separate required stages. NaN/invalid packed input payloads are not generated; invalid global route IDs and finite analytic numeric edges are covered.
