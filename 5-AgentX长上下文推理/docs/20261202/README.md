# AgentX C64：12 月 2 日实验记录

本轮使用 DeepSeek-V4-Flash-0731、四张 RTX PRO 6000 Blackwell 96GB，保持 `agentx-256k-v1`、C64、1,200 秒正式窗口、recorded history、原输出目标与 seed 42。

两次服务配置均在预热阶段退出，没有进入正式窗口。本轮没有新的 tok/s 成绩，2,000 tok/s 目标未达到。此前 1,632.77 tok/s 的原始成绩保留；本轮发现实际切批次执行存在数值差异，需继续查清后再推进该路径。

## 已完成

| 内容 | 结果 | 原始证据 |
|---|---|---|
| native BF16、no-ragged、tiled selector | 选定 mixed 目标向量两轮与 stable1400 逐字节相同，完整 128-token 输出一致 | `results/agentx-2000-native4567-20261202-01/quality-q4567initial02/` |
| 显式不切批次 | 同 rank 的串行与四卡并行目标向量逐字节一致；mixed 与 balanced 的完整 128-token 输出一致 | `results/agentx-2000-nosplit4567-20261202-01/per-rank-target/`、`quality-nosplitq01/` |
| 长输出 | 4,097、4,100、65,536、131,072 输入各生成 1,024 tokens，串行与并行全部 4,096 个输出 ID 一致 | `results/agentx-2000-nosplit4567-20261202-01/long-output1024/` |
| 共享文件 KV | 16 条请求覆盖跨 rank 读取、同 rank 复用与新 salt；完整 32-token 输出对照通过 | 两轮各自的 `sharedfs-*/qualification.json` |
| FP8 通信算子 | 13 组四卡形状 × int32/int64，双私有工作区，A/B/A eager 与 CUDA Graph；route、partial、BF16 ReduceScatter 通过原 L2≤0.03、cosine≥0.999 门槛 | `results/packetnosplit4567-operator-20261202-01/summary.json` 与 `rank*.jsonl` |
| FP8、PV 候选 | 源码、配置生成器、启动器、同 rank 数值门、完整长输出门和 CPU 贯通检查已保存 | `work/agentx-c64-gpu4567-20261202/packet-nosplit/`、`pv-nosplit/` |

FP8 和 PV 候选尚未启动模型服务，也没有正式吞吐结果。算子检查和选定输出对照分别记录各自覆盖范围。

## 两次压测

| 服务代次 | Job ID | 退出位置 | 状态 |
|---|---|---|---|
| `agentx-2000-native4567-20261202-01` | `f6fc6c19b0f945ad8d189a9dfdf23f2d` | 823.91 秒，root primer `stream_error` | failed |
| `agentx-2000-nosplit4567-20261202-01` | `77f2aaa74a4441d7ad69fc7f27f757b2` | 1,626.79 秒，lane 0 root warmup `request_error` | failed |

两次都早于 1,800 秒预热总上限。原始 `runner.log`、空的 `requests.jsonl`、缺失产物清单、服务日志和入口事件均保留。已到达入口的请求记录中，上游状态均为 200；现有错误类别不足以确定是评测客户端、隧道还是其他传输环节导致。不能把这两轮预热日志中的瞬时值记为正式吞吐。

## 数值对照

同一长输入在不同 EP rank 上已有 BF16 数值差异。跨配置比较必须使用相同 rank、prompt 哈希、位置、query token 和请求设置。

不切批次时，四个 rank 各自的串行与 balanced 执行逐字节一致。实际双批次执行的 rank 2 与该 rank 的不切批次结果仍有差异：65,536-token 输入的目标向量 relative L2 约 0.10393、cosine 约 0.99509。该失败保留在 `balanced-target-crossreference/`；其他 rank 与单独 rank 2 历史参考的直接比较也保留，但不能据此单独归因于切批次。

## 源码入口

- `nosplit/no_split.py`：在原生 DP 同步函数调用时显式将 `allow_ubatching` 设为 false，保留原通信与数学实现。
- `packet-nosplit/packet4567/dispatch.py`：在已加载专家所有权和确定性计划约束下，固定选择 source-FP8；支持 gathered rows 1–34,304，byte packet 仅用于 128/192/256/384/512 行。
- `pv-nosplit/pv4567/worker.py`：在原 no-ragged worker 前加载固定来源的 native PV 实现，随后只执行一次父初始化。
- `bench/`：固定 profile/runner/assets 的 C64 客户端和逐字节转发入口。
- `quality/` 与候选内同名目录：同 rank 全词表目标向量、完整输出、跨 rank 缓存和实际分支状态检查。

`packet/`、`packet-wide/` 是后续候选的来源依赖；相关清单仍引用这些文件，因此一并保存。旧工作目录中的 EP、FC1、selector、cache、PV 和 packet 包已按来源闭包补齐，原始源码与执行时的设备绑定转换分别记录 SHA256。

## 接着运行

先在 CPU 上核对归档：

```bash
python3 -B 5-AgentX长上下文推理/tools/check_20261202.py
```

候选 README 给出算子检查、构建配置、准备独立 tmpfs、启动服务和质量检查的完整命令。保存的命令采用服务器原绝对路径，设备为物理 GPU 4–7、服务端口 18131；在另一台机器上应重新绑定路径、设备和运行代次，并重新验证，历史 owner 与 PID 不可复用。

本轮保留了运行时版本、依赖源码和二进制 SHA256；运行环境与模型需另行准备。大张量以同名 `.README.md` 记录服务器原件位置，四份压缩性能轨迹直接保留。`SOURCE-MANIFEST.json` 覆盖本轮复制文件，`ARCHIVE-MANIFEST.json` 覆盖全部新增归档，`EXTERNAL-RUNTIME.json` 记录外部运行依赖和服务器保留张量。

收口时两轮模型、评测、入口与隧道均已停止，旧 CPU KV 和 tmpfs 已释放，GPU 4–7 空闲。
