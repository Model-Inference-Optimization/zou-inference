# Synthetic 与 Prose C64 的 DSpark K2 / K3 对照

端到端 output tok/s 取官方 `agg.output_tps`，覆盖 prefill 至请求结束。窗口吞吐按官方字段填写，— 表示缺测或缺少可比的对照。相对变化要求正式评测有效，且 profile、runner、素材、评测生效参数、模型名与 GPU 数一致。

## Synthetic · 目标 5,000 tok/s

| 方案 | 端到端 output tok/s | 对照变化 | 窗口 output tok/s | TTFT 均值 / P95 (s) | TPOT 均值 (ms) | 平均 ISL | 平均 OSL | 平均并发 | 正式成功 / 失败 | 预热失败 | 产物 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DSpark K3 + b12x | 1,654.9 | — | — | 1.84 / 3.24 | 31.17 | 4,100 | 1,024 | 54.51 | 213 / 0 | 0 | [result.json](<../results/dspark-k3-b12x/c64-r1/synthetic-v1/result.json>) |
| DSpark K2 + b12x | 1,650.0 | -0.3% | — | 2.15 / 3.90 | 31.03 | 4,100 | 1,024 | 54.62 | 210 / 0 | 0 | [result.json](<../results/dspark-k2-b12x/c64-r1/synthetic-v1/result.json>) |

## Prose · 目标 2,000 tok/s

| 方案 | 端到端 output tok/s | 对照变化 | 窗口 output tok/s | TTFT 均值 / P95 (s) | TPOT 均值 (ms) | 平均 ISL | 平均 OSL | 平均并发 | 正式成功 / 失败 | 预热失败 | 产物 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DSpark K3 + b12x | 705.4 | — | — | 2.43 / 6.12 | 66.07 | 11,857 | 296 | 50.79 | 301 / 0 | 0 | [result.json](<../results/dspark-k3-b12x/c64-r1/prose-v1/result.json>) |
| DSpark K2 + b12x | 759.8 | +7.7% | — | 2.19 / 4.49 | 62.87 | 11,906 | 296 | 51.99 | 316 / 0 | 0 | [result.json](<../results/dspark-k2-b12x/c64-r1/prose-v1/result.json>) |

## Speculative decoding

计数器取同一服务进程的终值减起值，范围为该轮快照之间的全部负载，包含预热。

- DSpark K2 + b12x 在该轮前后快照区间内接受 224,988 / 339,402 个草稿 token（66.3%），草稿 169,701 次，含 bonus token 的平均接受长度 2.33。
- DSpark K3 + b12x 在该轮前后快照区间内接受 247,803 / 436,911 个草稿 token（56.7%），草稿 145,637 次，含 bonus token 的平均接受长度 2.70。

两轮使用 TP4、b12x、GPU 4–7 和同一 seed 42。按验证轮次计算，前两位置的接受率为 77.25% / 55.14%（K3）与 77.42% / 55.16%（K2），K3 第三个位置为 37.76%。快照覆盖 Synthetic、Prose 和预热，因此接受率无法按档归因。K3 到 K2 的 CUDA graph 每卡占用从 4.75 增至 5.27 GiB，满长等效 KV 容量从 3,527,488 增至 3,659,216 tokens。[K3 服务日志](../results/dspark-k3-b12x/c64-r1/service.log) · [K2 服务日志](../results/dspark-k2-b12x/c64-r1/service.log)
