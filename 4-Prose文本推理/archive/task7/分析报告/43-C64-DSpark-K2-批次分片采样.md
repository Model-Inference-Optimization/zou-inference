# C64 候选对照

端到端 output tok/s 取官方 `agg.output_tps`，覆盖 prefill 至请求结束。窗口吞吐按官方字段填写，— 表示缺测或缺少可比的对照。相对变化要求正式评测有效，且 profile、runner、素材、评测生效参数、模型名与 GPU 数一致。

## Synthetic · 目标 5,000 tok/s

| 方案 | 端到端 output tok/s | 对照变化 | 窗口 output tok/s | TTFT 均值 / P95 (s) | TPOT 均值 (ms) | 平均 ISL | 平均 OSL | 平均并发 | 正式成功 / 失败 | 预热失败 | 产物 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 基线对照 | 1,650.0 | — | — | 2.15 / 3.90 | 31.03 | 4,100 | 1,024 | 54.62 | 210 / 0 | 0 | [result.json](<../results/dspark-k2-b12x/c64-r1/synthetic-v1/result.json>) |
| 批次分片采样 | 1,684.1 | +2.1% | — | 2.51 / 5.61 | 30.46 | 4,100 | 1,024 | 55.38 | 218 / 0 | 0 | [result.json](<../results/dspark-k2-b12x-batch-sharded/c64-seed42/synthetic-v1/result.json>) |

## Prose · 目标 2,000 tok/s

| 方案 | 端到端 output tok/s | 对照变化 | 窗口 output tok/s | TTFT 均值 / P95 (s) | TPOT 均值 (ms) | 平均 ISL | 平均 OSL | 平均并发 | 正式成功 / 失败 | 预热失败 | 产物 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 基线对照 | 759.8 | — | — | 2.19 / 4.49 | 62.87 | 11,906 | 296 | 51.99 | 316 / 0 | 0 | [result.json](<../results/dspark-k2-b12x/c64-r1/prose-v1/result.json>) |
| 批次分片采样 | 762.3 | +0.3% | — | 2.36 / 5.10 | 62.63 | 11,968 | 295 | 52.52 | 323 / 0 | 0 | [result.json](<../results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1/result.json>) |

## Speculative decoding

计数器取同一服务进程的终值减起值，范围为该轮快照之间的全部负载，包含预热。

- 批次分片采样 在该轮前后快照区间内接受 230,502 / 348,164 个草稿 token（66.2%），草稿 174,082 次，含 bonus token 的平均接受长度 2.32。

## 运行配置

同为 seed 42、GPU 4–7、TP4、b12x 和 DSpark K2。候选启用批次分片采样，四个 rank 均确认 DSpark 顺序采样分片。启动日志中的物理 KV 池由 37,612 增至 37,695 块。每个配置测一轮。[候选服务日志](../results/dspark-k2-b12x-batch-sharded/c64-seed42/service.log)
