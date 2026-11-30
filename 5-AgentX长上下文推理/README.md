# AgentX 长上下文推理

DeepSeek-V4-Flash-0731 在 **4 × RTX PRO 6000 Blackwell 96GB** 上的长会话推理优化。采用 TP1 / DP4 / EP4，围绕历史重算、rank 负载不均、KV 加载等待和 sparse MLA prefill 实现请求分发、调度、分层缓存与注意力计算优化。

## 性能结果

| 配置 | C64 窗口吞吐 | 完整请求吞吐 | 正式请求成功数 |
|---|---:|---:|---:|
| K5、ReadyKV、native PV、384GiB tmpfs KV | **1,632.767 tok/s** | **1,565.262 tok/s** | **2,329 / 2,329** |
| K5、重算成本分发、ReadyKV、buffered 文件 KV | 1,451.615 tok/s | 1,426.892 tok/s | 2,146 / 2,146 |

当前默认配置对应第一行。评测使用组织 bench 的 `agentx-256k-v1`、C64 和 1,200 秒正式窗口，回放 recorded history、主任务与子任务。

| 指标 | 1632 配置 |
|---|---:|
| 窗口输出 | 1,959,320 tokens |
| 完整成功输出 | 2,117,904 tokens |
| 完整批次墙钟 | 1,353.066903628 s |
| token 加权缓存命中率 | 94.4597% |
| 实际时间平均并发 | 54.1517 |
| TTFT P50 / P95 | 4.6346 / 12.4122 s |
| TPOT P50 / P95 | 36.3070 / 60.1217 ms |
| E2E P50 / P95 | 18.9701 / 90.6399 s |
| 预热与 primer | 640 + 79 条请求 |

```text
窗口吞吐 = 1,959,320 / 1,200 = 1,632.7666667 tok/s
完整请求吞吐 = 2,117,904 / 1,353.066903628 = 1,565.2618465 tok/s
```

窗口统计正式截止前收到的输出；完整批次统计同一批请求直至最后一条结束。原始数据位于 `results/agentx-2000-tmpfs384-swa4096-20261130T081314Z-069fdd15/agentx-c64-01/`，job ID 为 `00efe5be0761442d9f91bf52a3bc9102`。其中 `requests.jsonl` 保存逐请求计时与 usage，`result.json` 保存聚合数据，`report.html` 展示测量曲线。

## 系统实现

### 请求分发：计入历史重算成本

请求入口根据已观察到的前缀、缓存反馈及各 rank 的待处理工作量选择目标 rank。重算成本项对新增工作使用 **β=4**，将历史复用收益与计算负载一起纳入分发。前缀记录随实际执行反馈更新。

对应源码位于 `runtime/candidates/workload_router/` 及 `work/agentx-c64-gpu0123-20261130/combo-v2/`。

### Prefill 调度：remaining 与 ReadyKV

`RemainingReadyKVPrefillScheduler` 组合 decode 调度、KV 加载就绪状态和剩余 prefill 工作量。在混合批中，ordinary prefill 共享 **6,144 tokens** 配额，每个竞争请求最多分配 **4,096 tokens**；native prefill schedule interval 为 **8**。

短缓存命中请求、running prefill 和 waiting prefill 按相应预算进入执行；异步 KV 加载仍经过原生加载资格与每步限制。前缀 checkpoint 按 **4,096-token** 间隔保留，支持会话在历史中间位置分叉。

调度实现位于 `work/agentx-c64-gpu0123-20261130/combo-v2/`，入口类为 `task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler`。

### KV 缓存：GPU、CPU 与共享文件层

GPU KV 与 indexer KV 使用 FP8，block size 为 256。每个 rank 配置 **96GiB native CPU KV**，四 rank 合计 384GiB；共享 buffered 文件层为不同 rank 提供可复用的历史 KV。

文件层位于独立的 **384GiB tmpfs**，使用 4 个读线程和 4 个写线程。累计写入预算为 **364GiB**，保留 **16GiB** 文件系统空闲下限。跨 rank 共享账本记录已提交和已完成的写入量，存储准入同时检查文件容量、pending 写入与主机/cgroup 内存余量。

`OwnTmpfsNegativeFileSystemTierManager` 继承有界缺失查询：每个调度步最多 **64 次、累计 2ms** 探测；已有文件仍走原生异步查询与加载路径。每次运行使用独立空目录，并校验 mount、owner 和 generation。

tmpfs 实现位于 `work/agentx-c64-gpu0123-20261130/tmpfs384-v1/`，父查询实现位于同级 `negative-lookup/`。

### 注意力、投机验证与专家通信

Sparse MLA prefill 使用 source-pinned native transposed-PV 实现，调整 value 矩阵加载路径。CUDA 源码和头文件位于 `runtime/patches/task4_attention_second/`，对应 FlashInfer 依赖位于 `runtime/native-sources/`；worker 集成位于 `work/agentx-c64-gpu0123-20261130/nativepv/`。

计算栈沿用 FP8 packet dispatch、BF16 ReduceScatter、B12X MoE、FC1 register epilogue 量化写回、ragged query metadata 和工作区复用。DSpark K5 使用 greedy draft，`FULL_DECODE_ONLY` CUDA Graph 最大捕获 **192 验证行**。native DBO 的 decode/prefill 阈值均为 256。

GPU KV sizing 前额外预留 **2GiB transient activation**，indexer 单次调用分配上限为 **256MiB**。

## 关键配置

| 参数 | 值 |
|---|---|
| 并行 | TP1 / DP4 / EP4 / PP1 |
| 模型最大长度 | 327,680 |
| 每 rank 最大序列数 | 32 |
| 每 rank batched tokens | 8,576 |
| GPU memory utilization | 0.88 |
| 投机解码 | DSpark K5、greedy |
| KV / indexer KV | FP8 / FP8；block 256 |
| CPU KV | 96GiB/rank |
| 跨 rank 共享 KV | 384GiB tmpfs；364GiB 累计写入预算 |
| CUDA Graph | FULL_DECODE_ONLY；32 请求 / 192 行 |
| DBO 阈值 | decode 256 / prefill 256 |
| NCCL | Simple；16 channels |
| ordinary prefill / 单请求配额 | 6,144 / 4,096 tokens |
| 前缀保留 / prefill 调度间隔 | 4,096 tokens / 8 |

完整 argv 与环境变量见 `configs/agentx-2000-tmpfs384-swa4096-20261130T081314Z-069fdd15.json`。

## 软件与资源

| 组件 | 版本 |
|---|---|
| GPU | RTX PRO 6000 Blackwell Server Edition，4 × 96GB |
| 原测驱动 | 580.173.02 |
| Python / CUDA | 3.12 / 13.0 |
| vLLM | `0.34.0rc1.dev302+gbe47189f3` |
| vLLM commit | `be47189f37f6162991366ff6b91539f6e9d1f432` |
| PyTorch | 2.14.0 |
| FlashInfer / B12X | 0.7.3 / 1.5.1 |
| Triton / CUTLASS DSL | 3.8.0 / 4.8.0 |
| NCCL | 2.30.7 |

依赖锁位于 `runtime/venvs/`，模型使用官方 `deepseek-ai/DeepSeek-V4-Flash-0731`。

启动时要求 **1,056GiB 可用主机内存**，同时核对可见 memory cgroup 的额度，组成如下：

| 用途 | 容量 |
|---|---:|
| native CPU KV | 384GiB |
| 共享 tmpfs | 384GiB |
| 主机保留余量 | 256GiB |
| 额外运行余量 | 32GiB |

CPU KV 的共享区域会实际预触页，容器使用 `--shm-size=448g`。共享 tmpfs 单独挂载；本配置的共享 KV 使用内存文件系统。编译缓存和日志所在磁盘需保留至少 32GiB 可用空间。

## 源码结构

| 路径 | 内容 |
|---|---|
| `configs/` | 服务完整配置 |
| `work/agentx-c64-gpu0123-20261130/combo-v2/` | K5、重算成本分发、remaining/ReadyKV 调度 |
| `work/agentx-c64-gpu0123-20261130/nativepv/` | native PV worker 集成 |
| `work/agentx-c64-gpu0123-20261130/negative-lookup/` | 有界文件查询 |
| `runtime/patches/task4_attention_second/` | 注意力 CUDA 源码及头文件 |
| `runtime/patches/` | MoE、通信、graph、缓存和调度依赖 |
| `runtime/native-sources/` | 原运行环境的上游依赖源码 |
| `tmpfs-source-manifest.json` | 当前配置的源码及依赖文件大小与 SHA256 |
| `work/agentx-c64-gpu0123-20261130/tmpfs384-v1/` | tmpfs 容量准入、跨 rank 写入账本与运行时集成 |
| `results/` | 启动配置、日志、原始请求、数值与输出对照记录 |
| `container/` | 镜像、启动器、远程评测客户端和复算工具 |

## 构建与启动

在仓库根目录构建基础镜像和 AgentX 镜像：

```bash
bash 2-高并发推理/container/prepare_container.sh --build
docker build -f 5-AgentX长上下文推理/container/Dockerfile \
  -t zou-agentx:be47189f3 5-AgentX长上下文推理

docker run --rm zou-agentx:be47189f3
```

默认入口 `container/launch_tmpfs.py` 读取 1632 配置并输出启动计划，`--execute` 启动服务。镜像内使用以下路径，宿主机仓库位置不限：

```text
工程：/home/zoujiarui/aiinfra/task4
环境：/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3
模型：/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731
```

将 `MODEL_DIR` 设为本机权重目录：

```bash
MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731
RUN_ID="agentx-2000-published-$(date -u +%Y%m%dT%H%M%SZ)"
KV_ROOT="/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/tmpfs/$RUN_ID/shared-kv"

docker run -d --name zou-agentx \
  --gpus '"device=0,1,2,3"' \
  --shm-size=448g --cgroupns=host \
  --tmpfs "$KV_ROOT:rw,nosuid,nodev,noexec,size=384g,nr_inodes=1000000,mode=0700" \
  -p 127.0.0.1:8001:8001 \
  --mount "type=bind,src=${MODEL_DIR},dst=/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731,readonly" \
  zou-agentx:be47189f3 --run-id "$RUN_ID" --execute

docker logs -f zou-agentx
```

另开终端等待健康检查通过：

```bash
curl -f http://127.0.0.1:8001/health
```

启动器核对四卡、端口、模型元数据、依赖源码和内存容量，为本次运行创建 `results/published-runs/<run-id>/`、编译缓存和共享 KV 目录。`launch.json` 保存实际 argv、环境及部署路径。`RUN_ID` 将服务与 tmpfs 目录绑定，使用新的 ID 创建每次运行。`--cgroupns=host` 供运行时读取完整的可见内存层级。使用其他端口时，同时修改端口映射，并向入口传入 `--port`。

导出运行数据：

```bash
docker cp zou-agentx:/home/zoujiarui/aiinfra/task4/results ./agentx-results
```

## AgentX 评测

使用组织的 [inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)，部署与服务调用见其 [quickstart](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。

| 测量参数 | 设置 |
|---|---|
| Profile / 并发 | agentx-256k-v1 / C64 |
| Seed / temperature / thinking | 42 / 0 / false |
| 历史与子任务 | recorded history；primer、subagents 开启 |
| 输出 | exact target；continuous usage |
| 预热 | 每 lane 10 条；timeout 1,800 s |
| 正式窗口 / 排空 / 冷却 | 1,200 / 300 / 30 s |

在终端环境中提供 `BENCH_URL`、`BENCH_TOKEN` 和评测机可达的 `MODEL_URL`；模型启用认证时提供 `MODEL_API_KEY`。

```bash
python3 5-AgentX长上下文推理/container/bench_remote.py \
  --model-url "$MODEL_URL" --levels c64

python3 5-AgentX长上下文推理/container/bench_remote.py \
  --model-url "$MODEL_URL" --run --levels c64 --out ./agentx-c64-run
```

默认打印计划；`--run` 提交。客户端保存提交记录、结果及八份评测产物，并核对测试版本。完整并发档回归使用 `--levels full`。

```text
profile SHA256: ffaee4ffce903607faa750dd8d0ab93657395e6f12d8d8fe6e04fe517828d004
runner SHA256: 6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392
traces_256k.jsonl SHA256: e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef
agentx.toml SHA256: dbbafe3600433470fd15c3133c940ce66237d6dfc20be209c13624a830e89a7c
```

## 源码校验与结果复算

在仓库根目录执行：

```bash
python3 -I -S -B 5-AgentX长上下文推理/container/verify_tmpfs.py \
  --root 5-AgentX长上下文推理
python3 -I -S -B 5-AgentX长上下文推理/container/test_tmpfs.py
```

检查覆盖源码清单、63 份注意力实现文件、81 份 FlashInfer 依赖、服务配置一致性、逐请求 token 计数、窗口与完整批次吞吐，以及已保存的 native PV 数值测试和跨 rank KV 输出对照。镜像构建阶段另用 `--dependencies` 校验实际安装文件。

`container/launch_peak.py` 与 `container/launch_latest.py` 分别保留 1577、1451 的磁盘文件 KV 配置，供版本对照。容器构建和 GPU 吞吐复测在目标主机执行；本仓库文件检查在 CPU 上运行。
