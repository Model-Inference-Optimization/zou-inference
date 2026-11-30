# 040 — 今日基线确认 + 同配置重启隔离漂移来源

2026-11-05。目标：把单流推到 300 tok/s。第一步是确认当前真实锚点并定位 11-03 以来 ~6% 的掉速。

## 结论速览

- 今日（重启前）锚点单流：**window 275.82 tok/s，decode 284.94，TTFT p50 51.9 ms，CV 0.83%，accept 45.4%，prefix hit 0**。169 输入 / 512 输出 / 20 请求 × 3 轮，全部完成。
- 相比 11-03 六轮参考（window 293.81 / decode 302.06）掉速约 **6.1%**。
- 新外部因素：同事的 vLLM 任务在 GPU 0–3 上 100% 占用（PID 4137096，11-05 04:54 启动）。11-03 的 293.8 参考测量时该任务不存在。
- 本轮实验：**同配置重启**（变量只有一个：重启），隔离「服务老化/分配器漂移」与「外部争用」。

## 数据

### 今日基线 guard（重启前）

目录：`outputs/bench/control/guard-20261105T081821Z/`

| 轮 | output_tps | accept | prefix hit |
|---|---:|---:|---:|
| 1 | 275.822 | 0.4545 | 0 |
| 2 | 275.338 | 0.4468 | 0 |
| 3 | 279.521 | 0.4566 | 0 |
| 中位 | **275.822** | 0.4545 | 0 |

- 配置指纹：`start-b12x-final.sh`（TP4 / b12x / K=5 / cg1536 / 163840 / fp8 KV），服务自 11-03 07:12 连续运行。
- 每轮 20 个成功请求、10240 输出 token；服务端 `vllm:prefix_cache_hits_total` 增量 0。
- 测量时 GPU 4–7 SM 时钟 2317–2370 MHz（上限 2430），温度 34–35°C，无节流。

### 对照：11-03 参考

`outputs/bench/sota-baseline-20261103/control/post-screening-20261103-six-round-a/summary.csv`：window 293.81，CV 0.84%，6 轮。该时刻 GPU 0–3 无外部任务。

## 实验：同配置重启

- 停止旧服务 → 以**完全相同**的 `scripts/start-b12x-final.sh` 重启。
- 唯一变量 = 重启。若重启后回到 ~294，掉速主因是服务老化/分配器状态；若仍 ~276，主因是外部争用或持久环境因素。

## 归因

- 11-03 已记录一次「压力触发分配器回收 5,524 MiB → 单流 +6%」的漂移（见 `037-runtime-state-drift/diagnosis.md`），方向与本轮相反。
- 今日掉速方向与 037 相反，且显存 92,139 MiB 更接近 037 的「快」态（91,311）而非「慢」态（95,583），单用显存无法解释今日数值。
- 因此重启隔离实验是必要的：区分「分配器/老化」与「PCIe/电源等外部争用」。

## 局限

- 无法控制同事任务（红线：GPU 0–3 不碰）。争用假设只能通过其启停时间与测量时间的相关性间接验证。
- 3 轮 guard 的 CV 0.83%，达到 <5% 契约；如需更紧的分辨率，后续补到 6 轮。

## 更正：SOTA 配置是 n128pad，不是 start-b12x-final.sh

- 第一次重启误用了 `scripts/start-b12x-final.sh`。guard 随即报 `SOTA validation failed: pdl_enabled, n128pad_pythonpath, n128pad_loaded_log`，说明真正 SOTA（11-03 的 293.8）跑的是 `scripts/start-b12x-n128pad.sh`。
- 该脚本在 final 基础上多两个环境变量：`B12X_MHC_PDL=1`（MHC PDL）与 `PYTHONPATH=patch_n128`（`weights_proj` N64→128 零填充，微基准 35.2→15.2 µs）。
- 旧服务（11-03 起）能通过 guard 的 SOTA 校验 → 它确实带 n128pad 补丁。今日 275.8 是在该 SOTA 配置下测得的。
- 已改为用 `start-b12x-n128pad.sh` 重启，重新隔离「老化 vs 争用」。父进程 env 已确认 `B12X_MHC_PDL=1`、`PYTHONPATH=.../patch_n128`。
