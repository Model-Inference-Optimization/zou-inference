# Task3：DSpark 在线验证预算

本分支直接接入 nightly `be47189f3` 的真实 GPUModelRunner / DSpark / AdaptiveVerificationManager。上游已经支持整数总预算产生的小数平均深度；本次增量是在线实测成本反馈、实际 Graph bucket 定价、可选精确小数平均目标，以及 SM120 的 adaptive metadata 接通。

## 最小接入

在新 worker 中，将本目录加入 `PYTHONPATH`，使用：

```text
--worker-extension-cls continuous_budget_nightly.Task3ContinuousBudgetWorkerExtension
```

现有 DSpark K3 speculative config 中设 `enable_adaptive_verification=true`。保留原生 FULL CUDA Graph。EP4 时，现有 B12X EP v2 / fusion adapter 必须先装好。用本入口替换旧 varlen worker extension；不要把两种 indexer profile 叠装到同一个 worker。

支持 TP1/DP4、EP0 或 EP4+AgRs、K3、FP8 indexer。当前不支持 DBO、CP、LoRA。没有修改 sitecustomize、服务 launcher、共享虚拟环境、模型权重或现有服务。

默认不设置目标深度：每批在所有合法整数总预算里，用位置 survival probability / 在线估计总成本选预算。位置概率直接来自原生 stale confidence，复用 native confidence head 或在线接受率估计器。

可选对照：

```text
TASK3_SPEC_TARGET_DEPTH=2.4
TASK3_SPEC_DEPTH_CAP=2.8
TASK3_SPEC_SAMPLE_EVERY=8
TASK3_SPEC_EVENT_RING=8
TASK3_SPEC_COST_ALPHA=0.2
TASK3_SPEC_LOG_EVERY=128
```

目标与上限按有草稿的请求数计算，精确有理数余数跨步分配；不积攒因 capacity 不足而未执行的整数预算。不设 target 时才自动优化预算。上限也是长期平均上限，并非每步严格上限。常规实验只需比较自动模式与一个固定目标，其他默认值无需逐项扫参。

## 实际节约范围

- **DSpark 仍生成固定 K3 草稿**，没有改变 draft backbone、Markov head 或 token 内容。
- 减少的是目标模型的验证 token，保留 native `compact_batch`、GPU `reallocate_drafts` 和拒绝采样。
- Graph 内同一个 padded shape 定价相同，不把逻辑 token 减少包装成物理计算节约。
- 每 8 步采样一次 4 个 CUDA event，事件 `query()` 就绪后才读耗时；在线路径没有新建 CPU/GPU 同步点。事件环满时跳过采样。
- 实测分为 target forward、target 后采样/拒绝/准备间隔、draft。在线目标成本包含三者；初始化成本仍来自原生 profiling。
- 实际 shape 从 **DP 同步后的 batch descriptor** 获取，按执行模式、上下文数量级和 shape 更新成本。选择下一预算时仍是本 DP rank 的预测，无法提前知道其他 rank 本步预算，因此不能保证预测等于最终同步 padding。

## CPU 验收

```sh
CUDA_VISIBLE_DEVICES='' /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task3/runtime/patches/spec_budget_research/verify_budget_cpu.py
CUDA_VISIBLE_DEVICES='' /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task3/runtime/patches/spec_budget_research/verify_adaptive_metadata_cpu.py
```

预算 12 项已通过：60 组真实 upstream get_num_tokens AST 对照、native compaction、2.4 精确长期预算、混合 prefill、logits 上限、成本反馈改变选择、Graph bucket/模式/上下文分离、原始输入不变、真实实例 hook 链、异步事件不阻塞/不提前复用。

metadata 合同另覆盖 17 个源码/二进制指纹、真实 native compact/split、真实 Triton metadata AST 在 CPU 的执行、CPU/device qlens 不一致、padding、zero-query AST 分支。CPU 检查均没有导入 torch/vLLM 或占用 GPU。

## 最小 GPU canary（由主代理安排空闲卡）

```sh
CUDA_VISIBLE_DEVICES=7 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task3/runtime/patches/spec_budget_research/probe_budget_gpu.py --run-gpu --json /home/zoujiarui/aiinfra/task3/runtime/patches/spec_budget_research/gpu-canary.json
```

只接受一张物理 GPU 4–7。检查 native GPU admission、native reallocate、真实 metadata kernel 同一 CUDA Graph bucket 的多种 qlens 重放，以及实际异步计时。该 probe 的 TP broadcast 是明确的单卡 identity stub，**不能当作分布式或完整模型验收**。

canary 通过后，用相同输入/种子/T=0 的完整模型小批对比固定 K3 输出；覆盖 CPU `[3,3,2,2]` / device `[1,4,4,1]`、混合 prefill、空闲 DP rank 和图内变形。再跑原 C128 / 128K 独立 SWE-bench 历史的完整请求窗口，保留排队、TTFT、尾部和输出长度口径；同时报告实测平均预算、draft/target 时间和 graph padding。T>0 必须另做采样分布检验，不能用逐 token 相等代替。

**目前只完成 CPU 验收，未运行 GPU canary、完整模型或吞吐实验，尚无提速结论。**
