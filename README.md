# DeepSeek V4 Flash 四卡推理优化

面向 **DeepSeek-V4-Flash-0731** 的推理系统优化，运行于 **4 × NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB**。围绕单请求延迟、长历史高并发、无缓存吞吐和多轮会话，分别实现计算内核、专家并行通信、投机解码、请求调度与分层 KV 缓存优化。

仓库前五个项目围绕 DeepSeek-V4-Flash-0731 四卡工作负载组织；第六个项目独立使用 DeepSeek-V4.1-Flash-1017 与 DeepInfer 八卡。各项目证据与复现范围以自身 README 为准。

## 性能结果

| 编号 | 项目 | 输出吞吐 | 工作负载 | 统计方式 |
|---|---|---:|---|---|
| 1 | [单流推理](1-单流推理/README.md) | **294.50 tok/s** | C1；169 输入 / 512 输出；前缀缓存命中 0 | 六轮完整请求吞吐中位数，含 TTFT |
| 2 | [高并发推理](2-高并发推理/README.md) | **3,044.50 tok/s** | C128；131,072 输入 / 1,024 输出；每请求复用 126,976 tokens | 256 条请求完整批次 |
| 3 | [Synthetic 吞吐优化](3-Synthetic吞吐优化/README.md) | **2,361.225 tok/s** | C64；实际 4,100 输入 / 1,024 输出；缓存命中 0 | 两轮 120 秒窗口均值 |
| 4 | [Prose 文本推理](4-Prose文本推理/README.md) | **958.79 tok/s** | C64；六类多轮文本，实际缓存命中率76.33% | 120秒正式窗口；435/435正式成功 |
| 5 | [AgentX 长上下文推理](5-AgentX长上下文推理/README.md) | **1,632.767 tok/s** | C64；长历史、多轮与子任务；实际缓存命中率 94.46% | 1,200 秒窗口 |
| 6 | [DeepInfer 八卡推理优化](6-DeepInfer八卡推理优化/README.md) | **1,146.30 tok/s** | V4.1-Flash-1017；8 卡；synthetic-v1 C64；4096 输入 / 1024 输出 | 单轮完整请求吞吐；128/128 成功，仍需重复与质量验证 |

单流六轮均值为 **293.81 tok/s**，传统 TPOT 倒数约 **302.06 tok/s**。Prose 含排空的完整请求吞吐为 **969.04 tok/s**。各项目 README 给出计时边界、请求计数和原始结果位置。

### 计量定义

**固定窗口输出吞吐**：统计正式窗口截止前收到的输出 tokens，并除以窗口时长。Synthetic 与 Prose 使用 120 秒，AgentX 使用 1,200 秒。

**完整请求输出吞吐**：统计该批请求的成功输出 tokens，除以从首个正式请求派发至最后一个正式请求结束的墙钟时间，包含 TTFT、排队、生成及排空。

**单请求 TPOT**：根据首个与最后一个内容块的时间差、输出 token 数估算每 token 延迟；其倒数用于描述单请求 decode 速度。SSE 内容块可以包含多个 tokens。

## 优化实现

### 单流：缩短投机验证路径

采用 TP4 与 DSpark K5。将 B12X tiny-decode 的路由范围从 `m ≤ 4` 扩展至 `m ≤ 8`，覆盖 K5 对应的小批验证；启用 mHC PDL，并对 indexer `weights_proj` 的输出维度做 N64→128 零填充。源码、补丁前后 SHA256 和六轮测量保存在 [单流项目](1-单流推理/README.md)。

### 高并发：组合专家通信与计算

采用 TP1 / DP4 / EP4，将请求分散到四个 DP rank，通过专家并行执行 MoE。FP8 packet dispatch / AllGather、BF16 ReduceScatter、FC1 register epilogue 量化写回、ragged query metadata 与工作区复用共同组成执行路径。DSpark K4 和完整 decode CUDA Graph 覆盖批量验证；phase/cohort admission 在 KV 分配前协调 prefill。实现见 [高并发项目](2-高并发推理/README.md)。

### Synthetic：控制持续到达时的 prefill 干扰

在并行执行栈上加入 cohort 调度窗口，保持每条请求的完整新输入处理，并将 cohort 年龄上限设为 30 秒。配置使用 8 个 NCCL channels、K4 和 160 行 decode graph，以固定输入输出、零缓存命中的连续负载衡量吞吐。实现见 [Synthetic 项目](3-Synthetic吞吐优化/README.md)。

### Prose：匹配多轮文本的批处理路径

使用独立 vLLM 0.34.0 环境、TP4 / EP4、FlashInfer 内嵌 B12X、DSpark K2 和 batch-sharded sampling。采用解码优先调度，runner容量8192、实际预算4096；prefill graph8192、前缀保留4096；大形状激活用8元素分块INT8归约，小形状保留BF16，NCCL AllReduce Simple16，workspace512MiB。实现见 [Prose 项目](4-Prose文本推理/README.md)。

### AgentX：减少历史重算与 KV 等待

在 TP1 / DP4 / EP4 上组合重算成本感知请求分发、remaining/ReadyKV prefill 调度、GPU→CPU→共享 tmpfs KV 分层缓存与 sparse MLA native PV 实现。1,632.77 tok/s 配置使用 DSpark K5、192 行验证图、每 rank 96GiB CPU KV 和独立的 384GiB 共享 tmpfs；该轮正式 2,329 条请求全部成功。实现见 [AgentX 项目](5-AgentX长上下文推理/README.md)。

12 月 2 日补齐同 rank 数值与完整长输出对照、FP8 通信算子检查和未运行候选。两次新压测止于预热，没有新增正式成绩；切批次数值差异与传输错误待查。见 [最新实验记录](5-AgentX长上下文推理/docs/20261202/README.md)。

### DeepInfer 八卡：V4.1-Flash 在线 C64

在 8 × RTX PRO 6000 Blackwell 上自建最小 OpenAI 流式网关，比较 NCCL MoE、nextn、YoCo compact 与 prefill batch。当前单轮最佳 1,146.30 输出 tok/s，比重复基线 1,140.41 高约 0.52%；尚不能宣称稳定优化或 SOTA。源码、配置和评测结果见 [项目六](6-DeepInfer八卡推理优化/README.md)。

## 软件环境

| 项目 | vLLM | PyTorch / CUDA | FlashInfer / B12X | 部署入口 |
|---|---|---|---|---|
| 单流 | 0.32.0 | 2.13.0+cu130 / 13.0 | 0.7.0.post1 / 1.5.1 | 独立 venv、参数化启动器 |
| 高并发 | `0.34.0rc1.dev302+gbe47189f3` | 2.14.0 / 13.0 | 0.7.3 / 1.5.1 | 固定 runtime 容器 |
| Synthetic | 同高并发 | 同高并发 | 同高并发 | 高并发基础镜像 + Synthetic 镜像 |
| Prose | 0.34.0 | 2.14.0+cu130 / 13.0 | 0.7.3 / FlashInfer 内嵌 B12X | 独立 venv、运行时准备工具 |
| AgentX | 同高并发 | 同高并发 | 同高并发 | 高并发基础镜像 + AgentX 镜像 |
| DeepInfer 八卡 | 不使用 vLLM | Python 3.12 / CUDA 13.0 | DeepInfer 78f57c13 / DeepGEMM-sm120 b64107f2 | 独立 venv、自建在线网关 |

nightly runtime 固定到 vLLM commit `be47189f37f6162991366ff6b91539f6e9d1f432`。项目内保留 requirements lock、wheel 元数据和所需依赖源码快照，构建及启动时核对文件 SHA256。

高并发与 AgentX 的 CPU KV 为 **96GiB/rank × 4 = 384GiB**，容器使用 `--shm-size=448g`。高并发启动需要至少 **448GiB 可用主机内存**；AgentX 当前配置另设 **384GiB tmpfs**，按 CPU KV、tmpfs 与运行余量合计需要 **1,056GiB 可用内存**。Synthetic 当前配置使用 GPU KV。

## 获取与运行

```bash
git clone https://github.com/Model-Inference-Optimization/zou-inference.git
cd zou-inference
python3 -I -S -B tools/check_repository.py
```

检查工具使用 Python 3.12+ 和 Bash，在 CPU 上核对全部发布文件、源码清单、语法及保存的测量数据。运行步骤见 [开始使用.md](开始使用.md)，检查项目见 [测试说明.md](测试说明.md)。

高并发、Synthetic 与 AgentX 共用基础镜像；在仓库根目录构建：

```bash
bash 2-高并发推理/container/prepare_container.sh --build

docker build -f 3-Synthetic吞吐优化/container/Dockerfile \
  -t zou-synthetic:be47189f3 3-Synthetic吞吐优化

docker build -f 5-AgentX长上下文推理/container/Dockerfile \
  -t zou-agentx:be47189f3 5-AgentX长上下文推理
```

前五项按所选项目 README 设置四张 GPU、模型目录和端口，使用 DeepSeek-V4-Flash-0731 权重。第六项需要八卡与 V4.1-Flash-1017 权重，独立构建和服务入口见 [项目六](6-DeepInfer八卡推理优化/README.md)。

## 评测工具

Synthetic、Prose 与 AgentX 使用组织的 **[inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)**，部署与调用见该仓库的 [quickstart](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。使用者需要组织 bench 仓库或现有服务的访问权限。

| 负载 | Profile | 本仓库客户端 | 认证环境变量 |
|---|---|---|---|
| Synthetic | `synthetic-v1` | `3-Synthetic吞吐优化/container/bench_remote.py` | `BENCH_API_TOKEN` |
| Prose | `prose-v1` | `4-Prose文本推理/tools/bench_remote.py` | `BENCH_API_TOKEN` |
| AgentX | `agentx-256k-v1` | `5-AgentX长上下文推理/container/bench_remote.py` | `BENCH_TOKEN` |
| DeepInfer 八卡 | `synthetic-v1` C64 | `6-DeepInfer八卡推理优化/bench/bench_remote.py` | `BENCH_API_TOKEN` |

客户端使用 `BENCH_URL` 连接评测服务，模型地址需从评测机可达；模型启用认证时提供 `MODEL_API_KEY`。每个项目记录对应的 profile、runner 和语料 SHA256，便于固定测试版本。

单流使用项目内 matrix runner 与短代码 prompt；高并发使用项目内 C128 runner 和固定 token 语料。

## 仓库结构

```text
1-单流推理/               TP4、tiny-decode m8、mHC PDL、indexer padding
2-高并发推理/             DP/EP、通信与 MoE、长历史 C128、基础镜像
3-Synthetic吞吐优化/      cohort 调度、零缓存 C64、固定窗口评测
4-Prose文本推理/          TP4/EP4、K2、解码优先调度、多轮文本
5-AgentX长上下文推理/     工作量分发、ReadyKV、分层 KV、native PV
6-DeepInfer八卡推理优化/  V4.1-Flash、DeepInfer、NCCL MoE、YoCo、C64 在线基线
licenses/                 上游许可
tools/                   全仓库检查工具
```

前五个项目的 `SOURCE-MANIFEST.json` 记录运行源码，`tools-manifest.json` 记录部署和测量工具；第六项保存自写源码、启动脚本和脱敏聚合测量文件，以固定上游提交恢复 DeepInfer。根目录 `RELEASE-MANIFEST.json` 覆盖全部发布文件。

原仓库：[ai4sci-z/zou-inference](https://github.com/ai4sci-z/zou-inference) · 组织 Fork：[Model-Inference-Optimization/zou-inference](https://github.com/Model-Inference-Optimization/zou-inference)。上游项目与许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。
