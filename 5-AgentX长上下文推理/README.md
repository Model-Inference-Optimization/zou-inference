# AgentX 长上下文推理

DeepSeek-V4-Flash-0731，4 × RTX PRO 6000 Blackwell 96GB。通过请求分发、prefill 调度、分层 KV 缓存和注意力算子优化，提高长历史、多轮及子任务场景的吞吐。

## 结果

| 配置 | C64 窗口吞吐 | 完整请求吞吐 | 正式请求成功数 |
|---|---:|---:|---:|
| K5、重算成本分发、ReadyKV、文件 KV 查询、native PV | **1,577.499 tok/s** | 1,558.056 tok/s | 2,284 / 2,287 |
| K5、重算成本分发、ReadyKV、buffered 文件 KV | 1,451.615 tok/s | 1,426.892 tok/s | 2,146 / 2,146 |

1577 配置使用 `agentx-256k-v1`、C64、1,200 秒测量窗口。窗口内输出 **1,892,999 tokens**，吞吐为 `1892999 / 1200`。实际 token 加权缓存命中率 **93.58%**，预热请求 719 条。

原始结果：`results/agentx-2000-negative-pv64-20261130T050933Z-ec1cc55d/agentx-c64-01/`，任务编号 `a456ecf831c84470b4edad93334ee14e`。`requests.jsonl` 保存逐请求计时和 token 记录，`result.json` 是汇总，`report.html` 可直接打开查看曲线。

窗口吞吐统计截止时刻前收到的输出；完整请求吞吐统计这批请求的全部输出，计时到最后一条请求结束。评测使用组织 bench 的 xbench 回放。

## 实现

- **请求分发**：TP1 / DP4 / EP4，根据已观察到的前缀和各 rank 待处理工作量分发请求，新增重算成本权重 β=4。
- **调度**：优先处理 decode、已就绪的 KV 加载和剩余工作较少的 prefill；混合批 ordinary prefill 配额 6,144 tokens，每个请求最多 4,096。
- **KV 缓存**：FP8 KV/indexer KV，block 256，前缀保留间隔 4,096；CPU KV 为 96GiB/rank，通过共享 buffered 文件层跨 rank 复用。
- **文件查询**：每个调度步最多 64 次、累计 2ms 的缺失文件探测；已有文件沿用原生异步加载，磁盘空闲预留 64GiB。
- **投机解码**：DSpark K5、greedy draft、FULL_DECODE_ONLY CUDA Graph，最大 192 验证行。
- **计算与通信**：B12X MoE、FP8 packet dispatch、BF16 ReduceScatter、FC1 量化写回融合、工作区复用和 DBO；native PV 优化 sparse MLA prefill 中的 value 矩阵加载。

每 rank 最多 32 条序列，`max-num-batched-tokens=8576`，GPU memory utilization 为 0.88，NCCL Simple/16 channels。

## 环境

| 组件 | 版本 |
|---|---|
| Python / CUDA | 3.12 / 13.0 |
| vLLM | `0.34.0rc1.dev302+gbe47189f3` |
| vLLM commit | `be47189f37f6162991366ff6b91539f6e9d1f432` |
| PyTorch | 2.14.0 |
| FlashInfer / B12X | 0.7.3 / 1.5.1 |
| Triton / CUTLASS DSL | 3.8.0 / 4.8.0 |
| NCCL | 2.30.7 |

模型使用官方 `deepseek-ai/DeepSeek-V4-Flash-0731`。依赖锁在 `runtime/venvs/`，模型权重由使用者准备。

## 源码

| 路径 | 内容 |
|---|---|
| `configs/agentx-2000-negative-pv64-20261130T050933Z-ec1cc55d.json` | 1577 配置的完整参数和环境变量 |
| `work/agentx-c64-gpu0123-20261130/combo-v2/` | K5、重算成本分发、remaining/ReadyKV 调度 |
| `work/agentx-c64-gpu0123-20261130/nativepv/` | native PV 与 K5 worker 集成 |
| `work/agentx-c64-gpu0123-20261130/negative-lookup/` | 文件 KV 查询 |
| `runtime/patches/task4_attention_second/` | 注意力 CUDA 实现、头文件和 Python 加载入口 |
| `runtime/patches/` | 通信、MoE、缓存和调度所用模块 |
| `runtime/native-sources/` | 对应安装环境的上游依赖源码 |
| `peak-source-manifest.json` | 1577 源码与依赖文件的路径、大小和 SHA256 |
| `results/` | 配置、运行日志、逐请求结果和输出对照测试 |

服务默认入口为 `container/launch_peak.py`，对应 1577 配置。`container/launch_latest.py` 保留 1451 配置。容器内部沿用实验目录，宿主机仓库可放在任意位置。

## 构建与启动

在仓库根目录执行，先构建高并发项目提供的基础环境：

```bash
bash 2-高并发推理/container/prepare_container.sh --build
docker build -f 5-AgentX长上下文推理/container/Dockerfile -t zou-agentx:be47189f3 5-AgentX长上下文推理

# 查看参数与源码检查结果。
docker run --rm zou-agentx:be47189f3
```

主机需有四张空闲 RTX PRO 6000 Blackwell、至少 448GiB 可用内存和充足磁盘。CPU KV 总量为 384GiB；文件 KV 在原测量中使用约 185GiB，建议额外准备至少 256GiB 可用磁盘。

```bash
MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731

docker run -d --name zou-agentx \
  --gpus '"device=0,1,2,3"' \
  --shm-size=448g \
  -p 127.0.0.1:8001:8001 \
  --mount "type=bind,src=${MODEL_DIR},dst=/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731,readonly" \
  zou-agentx:be47189f3 --execute

docker logs -f zou-agentx
curl -f http://127.0.0.1:8001/health
```

等待模型加载和图捕获完成，再开始评测。启动器检查显卡、端口、模型元数据和运行依赖，每次创建新的结果目录与文件 KV 目录。新日志和结果可导出到宿主机：

```bash
docker cp zou-agentx:/home/zoujiarui/aiinfra/task4/results ./agentx-results
```

## 评测

使用组织的私有仓库 **[Model-Inference-Optimization/inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)**，说明见 [docs/quickstart.md](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。同事需要该仓库或现有 bench 服务的访问权限。

参数为 `agentx-256k-v1`、C64、seed42、temperature0、thinking=false、exact output、recorded history、primer/subagents。每 lane 额外预热 10 条，测量 1,200 秒，排空 300 秒，冷却 30 秒。

```bash
# 在自己的终端设置 BENCH_URL、BENCH_TOKEN、MODEL_URL，
# 模型有认证时再设置 MODEL_API_KEY。MODEL_URL 要能从评测机访问。
python3 5-AgentX长上下文推理/container/bench_remote.py --model-url "$MODEL_URL" --levels c64
python3 5-AgentX长上下文推理/container/bench_remote.py --model-url "$MODEL_URL" --run --levels c64 --out ./agentx-c64-run
```

历史 runner SHA256 为 `6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392`。客户端核对 profile、runner 和素材版本；组织 bench 的最新版本与历史部署版本应分别确认。

## 本地检查

```bash
python3 -I -S -B 5-AgentX长上下文推理/container/verify_peak.py --root 5-AgentX长上下文推理
python3 -I -S -B 5-AgentX长上下文推理/container/test_peak.py
```

检查读取源码及保存的请求结果，不加载模型。原测机器已完成 native PV 数值测试、跨 rank KV 输出对照和正式窗口测量；容器配方需要在目标机器上构建并运行。
