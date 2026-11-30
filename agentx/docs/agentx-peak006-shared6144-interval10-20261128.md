# Task4 AgentX 共享 6,144 的 interval 10 试验

## 四卡配对回放

两轮均为物理 GPU 4–7、DSpark K4、共享 6,144-token prefill 配额、8,576-token 批预算、显存利用率 0.87、2 GiB 瞬时预留和 SWA 4,096。回放输入哈希匹配。四卡分别运行 16、17、20、18 条 65,536-token 暖请求，每条生成 2,048 tokens。暖 decode 稳定后加入五条 131,072-token 冷请求，其中两条交给 rank 2。 [Interval 8 对照](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-fourrank64k-shared6144-u87-20261127/fourrank-64k-five-cold/summary.json) · [Interval 10 候选](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/fourrank-64k-five-cold/summary.json)

| 指标 | Interval 8 | Interval 10 |
| --- | ---: | ---: |
| 五秒混合窗口暖输出 tok/s | 2,244.09 | 2,744.95 |
| 整组输出 tok/s | 2,453.47 | 2,443.37 |
| 整组耗时 | 59.27 s | 59.51 s |
| 冷请求 TTFT p95 | 48.72 s | 49.70 s |
| 请求失败和抢占 | 0 / 0 | 0 / 0 |

两轮四卡在混合窗口内分别推进了 16,384、16,384、24,576、16,384 个冷 prefill tokens。所有请求的缓存 token 计数逐条一致。71 条预热和 5 条冷请求的输出序列全部一致。71 条暖请求中有 29 条完整一致，相同输出前缀的中位数为 1,682 tokens。历史同配置复跑也出现暖输出序列差异。 [逐 token 对照](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/fourrank-64k-five-cold/interval8-token-comparison.json) · [同配置复跑记录](/home/zoujiarui/aiinfra/task4/docs/agentx-peak006-next-experiments-20261127.md)

## 正式五档

Job `70ed3aa1514742d09379cc709857dd20` 使用历史 HTTP/2 入口、`agentx-256k-v1`、Seed 42、每 lane 预热 10 条、每档 1,200 秒、exact output 和 continuous usage。五档均已结束，8 件原始产物通过校验。C32 主请求的一次 HTTP 520 发生在首 token 前，整轮 `passed=false`。五档预热均零失败。 [五档汇总](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/agentx-all-levels-historical/summary.json) · [逐请求账本](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/agentx-all-levels-historical/requests.jsonl) · [终态审计](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/agentx-all-levels-historical/continuation-review.json)

| 并发 | 正式窗口 tok/s | 前 240 秒完成 | 正式成功 / 失败 | 加权缓存命中 | 主请求 TTFT p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 38.82 | 15 | 46 / 0 | 94.80% | 6.11 s |
| C4 | 89.03 | 7 | 96 / 0 | 95.76% | 6.23 s |
| C8 | 133.53 | 41 | 230 / 0 | 94.53% | 8.11 s |
| C32 | 799.22 | 248 | 1,275 / 1 | 89.90% | 17.90 s |
| C64 | **1,294.99** | **321** | 1,871 / 0 | 88.34% | 70.68 s |

历史最高实测为共享 6,144、interval 8、显存利用率 0.88 的 **1,379.42 tok/s**，距 C64 目标 2,000 tok/s 差 620.58 tok/s。该轮 C64 前 240 秒完成 319 条，缓存命中率 90.29%，主请求 TTFT p95 25.82 秒，正式 2,047 条成功、1 条 HTTP 502，整轮未通过。Interval 10 正式成绩下降 6.12%，同时将显存利用率从 0.88 改为 0.87。相同 0.87 的节拍配对回放中，五秒混合窗口暖输出增加 22.32%，整组输出下降 0.41%。 [历史五档记录](/home/zoujiarui/aiinfra/task4/docs/agentx-peak006-6144-verification-20261127.md)

C64 的 300–1,200 秒内，日志采样的平均 decode 驻留从 59.47 条降到 47.80 条，平均剩余 prefill 从 37.33 万涨到 114.96 万 tokens。Interval 10 的正式窗内，短 prefill 在 359–363 个 rank 本地混合批获准，2,590–2,617 个候选步遇到节拍门限。这些计数按 rank 本地调度步汇总。 [Interval 8 调度账本](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-prefillinterval8-sharedadmission6144-20261127/agentx-all-levels-historical/c64-mixed-headroom.json) · [Interval 10 调度账本](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/agentx-all-levels-historical/c64-mixed-headroom.json) · [短 prefill 准入审计](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/agentx-all-levels-historical/continuation-review.json)

C64 正式窗口内，物理 GPU 4、5、6、7 的设备可用显存采样低点依次为 406、320、360、520 MiB。GPU 5 的低点出现在第 1,176 秒。最近的同 rank 调度样本记录 16 条 decode、3 条 prefill，KV 使用率为 32.99%。PyTorch 分配器余量需要另行测量。 [物理显存采样](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/agentx-all-levels-historical/c64-physical-vram-70ed3aa1514742d09379cc709857dd20.jsonl) · [终态审计](/home/zoujiarui/aiinfra/task4/results/agentx-peak006-shared6144-u87-interval10-20261128/agentx-all-levels-historical/continuation-review.json)

## 待测候选

- 低密度混合批 DBO 候选只在四卡达成同一调度决定、混合批最大本地行数为 161–4,288 且总行数小于其两倍时跳过拆批。CPU 验证覆盖 788 个 rank 用例，52 组输入触发切换。四卡回放待核对实际触发、冷热请求耗时、逐 token 输出和显存。 [Interval 10 配置](/home/zoujiarui/aiinfra/task4/configs/agentx-peak006-shared6144-u87-interval10-ragged-dbo-20261128.json) · [CPU 验证](/home/zoujiarui/aiinfra/task4/work/peak006-nccl-ab/verify_task4_agentx_ragged_dbo_cpu.py)
- SWA 2,048 候选从同显存的 interval 8、共享 6,144 对照派生。CPU 块池试验中，一次分叉多命中 2,048 tokens。四卡配对回放将每卡预热两条 131,072-token 历史，再加入七条独立长历史，用相同分叉输入测缓存命中、TTFT、抢占和剩余显存。 [0.87 配置](/home/zoujiarui/aiinfra/task4/configs/agentx-peak006-shared6144-u87-interval8-swa2048-20261128.json) · [压力回放](/home/zoujiarui/aiinfra/task4/work/peak006-nccl-ab/replay_swa_pressure.py)
