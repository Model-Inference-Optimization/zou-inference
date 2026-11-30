# Synthetic 与 Prose C64 的 DSpark K2 / K3 两种子对照

端到端 output tok/s 取官方 `agg.output_tps`，覆盖 prefill 至请求结束。窗口吞吐按官方字段填写，— 表示缺测或缺少可比的对照。相对变化要求正式评测有效，且 profile、runner、素材、评测生效参数、模型名与 GPU 数一致。

## Synthetic · 目标 5,000 tok/s

| 方案 | 端到端 output tok/s | 对照变化 | 窗口 output tok/s | TTFT 均值 / P95 (s) | TPOT 均值 (ms) | 平均 ISL | 平均 OSL | 平均并发 | 正式成功 / 失败 | 预热失败 | 产物 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DSpark K3 + b12x | 1,653.1 | — | — | 1.99 / 3.83 | 30.94 | 4,100 | 1,024 | 54.32 | 212 / 0 | 0 | [result.json](<../results/dspark-k3-b12x/c64-seed43/synthetic-v1/result.json>) |
| DSpark K2 + b12x | 1,660.3 | +0.4% | — | 2.19 / 4.03 | 30.92 | 4,100 | 1,024 | 54.85 | 217 / 0 | 0 | [result.json](<../results/dspark-k2-b12x/c64-seed43/synthetic-v1/result.json>) |

## Prose · 目标 2,000 tok/s

| 方案 | 端到端 output tok/s | 对照变化 | 窗口 output tok/s | TTFT 均值 / P95 (s) | TPOT 均值 (ms) | 平均 ISL | 平均 OSL | 平均并发 | 正式成功 / 失败 | 预热失败 | 产物 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DSpark K3 + b12x | 683.6 | — | — | 2.64 / 6.42 | 62.26 | 10,395 | 295 | 47.08 | 300 / 0 | 4 | [result.json](<../results/dspark-k3-b12x/c64-seed43/prose-v1/result.json>) |
| DSpark K2 + b12x | 741.7 | +8.5% | — | 2.02 / 4.31 | 63.60 | 10,729 | 296 | 50.61 | 318 / 0 | 0 | [result.json](<../results/dspark-k2-b12x/c64-seed43/prose-v1/result.json>) |

- DSpark K3 + b12x 预热失败分布为 `request_timeout` × 4。

## Speculative decoding

计数器取同一服务进程的终值减起值，范围为该轮快照之间的全部负载，包含预热。

- DSpark K2 + b12x 在该轮前后快照区间内接受 227,574 / 348,220 个草稿 token（65.4%），草稿 174,110 次，含 bonus token 的平均接受长度 2.31。
- DSpark K3 + b12x 在 seed 43 前后快照区间内接受 245,035 / 435,318 个草稿 token（56.3%），草稿 145,106 次，含 bonus token 的平均接受长度 2.69。

## 两种子正式结果

两种子均采用 TP4、b12x 与 GPU 4–7，各自的素材、运行器与评测参数一致。两种子的官方窗口吞吐字段均缺测。

| Seed | 负载 | K3 output tok/s | K2 output tok/s | 变化 | K3 正式成功 | K2 正式成功 |
|---:|---|---:|---:|---:|---:|---:|
| 42 | Synthetic | 1,654.92 | 1,649.97 | -0.3% | 213/213 | 210/210 |
| 42 | Prose | 705.42 | 759.84 | +7.7% | 301/301 | 316/316 |
| 43 | Synthetic | 1,653.11 | 1,660.31 | +0.4% | 212/212 | 217/217 |
| 43 | Prose | 683.55 | 741.67 | +8.5% | 300/300 | 318/318 |

Prose 两个种子的 K2 平均 TTFT 均低于 K3，seed 42 为 2.43 → 2.19 秒，seed 43 为 2.64 → 2.02 秒。平均 TPOT 分别为 66.07 → 62.87 和 62.26 → 63.60 毫秒。K3 seed 43 有 4 条预热超时，两轮 K2 的预热及正式请求均成功。[seed 42 逐档和接受率](33-C64-DSpark-K2与K3.md)
