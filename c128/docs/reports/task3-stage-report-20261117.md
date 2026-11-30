# task3 推理优化阶段报告

日期：2026-11-16/17

## 1. 阶段结论

本阶段保留的正式成绩是 **3044.4959568328422 aggregate output tok/s**。它来自固定 C128 合同，256/256 请求成功，缓存合同通过。

本阶段没有取得新的正式提升：

- split-K transpose reducer 完整 C128 为 **2972.560292144515 tok/s**，低于正式 SOTA 约 2.36%，不晋级。
- FC1 register epilogue + materialized full-I FC2 只通过局部数值和保护区检查，完整模型与正式吞吐未通过晋级条件。
- fulltile long-prefill attention 已通过独立 eager/graph 数值门，但第一次完整服务启动因 packet 行数配置超过实现上限而失败，没有性能数据。
- 失败候选退出后，原 SOTA 服务已恢复；报告写入前 `/health` 返回 HTTP 200，GPU 4–7 正常加载模型。

## 2. 统一测量口径

正式合同文件：`results/20261115T150822Z-f37ad671/measurement-source/workload-contract.json`。

- 模型：DeepSeek-V4-Flash-0731 官方权重。
- 并行：TP1、DP4、EP4，使用 GPU 4–7；GPU 0–3 未用于本轮实验。
- 128 个独立历史，每个历史两次正式请求，共 256 请求；客户端峰值并发 128。
- 每条请求输入 131072 token，实际 cached_tokens 全部为 126976。
- 每条请求固定输出 1024 token，温度 0，使用流式接口。
- aggregate output tok/s = 成功输出 token 总数 / 正式窗口墙钟时间，包含排队、TTFT、调度、decode 和尾部。
- 只有 256/256 成功、输入/缓存/输出计数正确且完整窗口结束，结果才可进入正式成绩。

3044.50 是整批服务吞吐，不是单请求 decode tok/s，也不是只统计 GPU kernel 的速度。

## 3. 正式基线

正式基线：`results/20261115T150822Z-f37ad671`。

- 输出吞吐：3044.4959568328422 tok/s
- 正式窗口：86.10423653598991 s
- 成功请求：256/256
- 输出 token：262144
- 审计：`results/20261115T150822Z-f37ad671/fixed-contract-audit.json`
- 恢复入口：`runtime/patches/balanced_k4_packet_20261115/launch.sh --execute`

基线包含 packed FP8 transport、B12X dynamic MoE、DP4/EP4、DBO、DSpark 投机解码 4 token、CUDA Graph decode replay、native KV offload 96 GiB、max-num-batched-tokens 8576 和 block size 256。

当前恢复服务 run：`results/service-runs/20261116T211147Z-tp1-dp4-ep1-b12x-offload96-mbt8576-blk256-logits512m-adapt0`。该 run 只表示服务已恢复并健康，不是新的正式成绩。

## 4. 候选结果

| 候选 | 实际验证 | 结果 | 决策 |
| --- | --- | ---: | --- |
| split-K transpose16 reducer | 完整 C128，256/256，合同审计通过 | 2972.560292 tok/s | 淘汰 |
| FC1 full-I 组合，N128/N256 | 单 GPU 数值、保护区和局部计时 | `full_model_qualified=false` | 不晋级 |
| FC1 + F1/S4、both-S4 | 单 GPU 局部 gate | `promote_any_candidate=false` | 不晋级 |
| fulltile streams + packet graph | 独立流 eager/graph 数值门 | 初始化失败，无吞吐数据 | 待修复 |
| AG/RS graph overlap 诊断 | 四卡诊断 trace | 混合阶段未验证 | 不作归因 |

### split-K reducer

证据：`runtime/patches/splitk_vector_20261116/operator-v2-results.json`、`integration-manifest.json` 和 `results/20261116T155351Z-8570449c/fixed-contract-audit.json`。

算子 gate 的 11 个 timing case 和 24 个 guard case exact 通过，但完整窗口为 88.18795053299982 s，输出吞吐 2972.560292144515 tok/s。部分 F-stride transpose 微基准的局部优势被正式路径中的 contiguous/C-order 和集成开销抵消，说明局部 kernel 更快不能直接推出端到端更快。

### FC1 full-I 组合

证据目录：`results/controllers/fc1-fulli-combo-20261116T161622Z/`。

该候选改变 FC1 register epilogue 和 materialized M16 full-I2048 FC2，保持 packet ABI 和权重布局不变。局部数值、scratch guard、output guard 和 intermediate guard 通过，但 `gpu_qualified=false`、`model_qualified=false`、`formal_throughput_score=null`，且 `promote_any_candidate=false`。M320 大致持平，M640 多数组合变慢，因此没有进入正式 C128。

### fulltile streams 启动失败

候选扩展：`runtime/patches/fulltile_streams_research/extension.py`；独立 GPU 证据：`runtime/patches/fulltile_streams_research/gpu-concurrency-evidence.json`。

实际启动时四个 worker 报错：`ValueError: Explicit positive decode global rows <=512 required`。原因是沿用了基线的 `TASK3_PACKED_FP8_FUSED_ROWS`，其中包含 520–640，而 packet worker 的 `selected_rows()` 明确限制全局行数不超过 512。服务在模型加载前退出，所以这次没有性能数据，不能归类为算法性能失败。

## 5. Trace 与调用链判断

当前正式路径为：packed FP8 dispatch/AG → B12X dynamic MoE → BF16 TopK weighting → RS/combine。

源码核对显示：vLLM `naive_dp_ep.prepare()` 做整批 dispatch/AG，B12X `PacketExperts.apply()` 做整批 MoE，`naive_dp_ep.finalize()` 做整批 reduce-scatter/combine。现有 `ready_queue` 在 `materialize_intermediate=True` 路径上没有形成可消费的 streaming queue。

因此，单独增加 CUDA event 或替换一个 reducer 不能形成真正的 AG→MoE→RS 分片流水。若继续优化，需要同时处理跨 rank 一致的 dispatch 分块、route metadata/workspace、分块 MoE 执行事件、token 顺序合并和 RS，以及 DBO/CUDA Graph/speculative decode 的动态形状约束。

已有 profile trace 只能支持 rank 不均衡和 collective 暴露的诊断线索。标记为 `valid_primary_result=false` 或 `trace_mixed_phase_verified=false` 的 trace，不能证明正式窗口中 AG、MoE 和 RS 严格串行，也不能直接换算端到端加速。

## 6. 收口后的下一步

本阶段停止盲目参数和局部 kernel 扫描，保留两个有边界的研究入口：

1. 修正 fulltile 候选的 packet 行数集合，使其不超过 512；先做 worker 初始化和短请求正确性，再决定是否值得完整 C128。
2. 若继续追求结构性收益，围绕 `materialize_intermediate` 下的分片协议重写，先完成跨 rank metadata/workspace/token-order 合同，再做四卡 canary。

在没有新的完整合同成绩前，task3 阶段 SOTA 保持 3044.4959568328422 tok/s。
