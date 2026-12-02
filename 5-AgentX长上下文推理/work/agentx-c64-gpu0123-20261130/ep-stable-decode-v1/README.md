# Stable decode 原语门禁与可选服务子包

当前只CPU/source就绪，不安装服务。原父包为不可变 `ep-stable-cutoff-v2`，prefill保持原native+passed stable primitive不变。decode重复门禁已由root实际确认random顺序变化及tie成员变化；本包只准备修复候选，完整模型数值仍要验收。

实际源码：`DeepseekV32IndexerMetadata.max_seq_len`来自未压缩common metadata；decode `seq_lens`已按compress_ratio=4向下取整。数学有效上界可由hostmax//4解释，但CUDA图会重放更长context，所以**服务repair始终使用完整预留score宽81920，加实际dynamic row_ends mask**，不按capture时hostmax切view。不能clip rowend、删有效列或把hostmax误当压缩长度。

实际模型预留score宽327680/4=81920。≤65536修复宽使用passed V2 `kernel.repair`完整原样；81920范围使用同一原样JIT `_repair`，BLOCK=131072。这是新增宽度/资源特化，必须先跑本包门禁通过，不得拿旧65536门禁替代。若131072block在SM120资源/编译不支持，保留失败并不启用服务；没有降阈值/截断的回退。

原语先行门禁（默认无torch/CUDA导入）：

```sh
CUDA_VISIBLE_DEVICES=0 WORLD_SIZE=1 TASK4_RUNTIME=0 PYTHONDONTWRITEBYTECODE=1 \
 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -B \
 /NEW/PACKAGE/gate.py --run-gpu --results /home/zoujiarui/aiinfra/task4/results/stable-decode-UNIQUE
```

依赖已在W/`stable-cutoff-primitive-v2`的passed kernel SHA1781...d7bf。门禁18case：padded81920×active513/1024/16384/32768/65536/81920 ×random/ties/zero，混合length0/1/511/512tail，最后一个有效列unique-max，masked tail超大score。每case native persistent一次→repair，3重复；两个私有流/1MiBworkspace/starts/status/output，A/B/A图重放完整81920特化，并将device row_ends在65536/81920间增长/缩小。guards、stable argsort oracle、input unchanged、geometryfailure控制、native/repaired原始tensor均保留。runtime资源与正确性待实测。

服务子包是optional：`build_config.build(run_id,prefill_gate,decode_gate)`只接受本门禁完整通过receipt后生成fresh `worker.StableDecodeWorker` config。继承prefillV2，原decode `SparseIndexerTopk.forward`调用一次，之后修复。SM120、auto=persistent、TP1DP4EP4/noDBO、noDCP/PCP、FP32/FP8/C4被锁定。只接受原 `_row_ends`返回view的 `seq_lens.numel()==num_rows`分支；额外allocation的length展开需另门禁。

模型前预分配8组stream-private guarded rows8576×4 status、zero starts、sticky counters；实际流首次映射slot，无热路径D2H/host sync/新tensorbuffer分配。修复score view及length reshape为原tensor视图。status聚合只诊断原语错误，不参与模型math。ready后beforeANYrealrequest须分别begin prefill/decode validation一次，startup状态保留；post-request检查四rank sticky/error/guards。预分配8slot之外新流拒绝。

原relativeL2≤.03/cosine≥.999及完整输出检查不变。所有本包结果formal_eligible=false/full_model_quality_qualified=false；primitive pass不是模型pass。包不含launch/stop/HTTP代码，也不改当前服务。
