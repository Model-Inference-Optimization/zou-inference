# Prose 文本推理：TP4 / EP4 与解码优先调度

**DeepSeek-V4-Flash-0731** 在 **4 × RTX PRO 6000 Blackwell 96GB** 上的 Prose C64 最高正式 **120 秒窗口输出吞吐为 846.27 tok/s**，390/390 正式请求成功。含排空的完整请求吞吐为 **862.63 tok/s**。

![当前配置的两种吞吐口径](docs/progress.svg)

## 实测结果

| 指标 | 结果 |
|---|---:|
| 120 秒正式窗口输出 | 101,552 tokens |
| 正式窗口输出吞吐 | **846.2667 tok/s** |
| 完整请求输出 / 墙钟 | 115,591 tokens / 133.997909761 s |
| 含排空完整请求吞吐 | **862.6329 tok/s** |
| 正式成功 / 总数 | **390 / 390** |
| 非正式成功 / 总数 | 67 / 68，1 条 `doc_qa` 预热请求超时 |
| 输入 / 缓存 tokens | 4,704,452 / 3,580,160 |
| token 加权缓存命中率 | **76.1015%** |
| 正式实际输入长度 | 300–48,702 tokens |
| 正式实际输出长度 | 141–1,800 tokens |
| TTFT P90 / E2E P95 | 6.1099 s / 26.7576 s |

窗口吞吐统计截止前收到的正式输出并除以 120 秒；完整请求吞吐统计整批成功输出，分母从首条正式请求派发至最后一条结束，包含 TTFT、排队、生成和排空。两者保存在同一份原始结果中，缓存命中和 cutoff 计数完整。

该配置测过一轮，待复测。组件数值和 CUDA Graph 检查已完成；`quality-target` 有一题 target-only 与 K2 首 token 不一致，完整质量验证待补。

原始结果：[result.json](archive/task7/results/prose-c64-20261130/tp4-ep4-k2-simple16/official/prose-v1/result.json) · [逐请求账本](archive/task7/results/prose-c64-20261130/tp4-ep4-k2-simple16/official/prose-v1/requests.jsonl) · [测评报告](archive/task7/results/prose-c64-20261130/tp4-ep4-k2-simple16/official/prose-v1/report.html) · [复算摘要](best-result.json)。Job：`bc99f59642ad46a2b847266589f59bd0`。

## Bench 测什么

`prose-v1` 回放六类多轮文本请求：角色对话、长文续写、文档问答、编辑改写、翻译、头脑风暴。各场景保留自己的历史、输入长度和 exact 输出目标。它同时测量长短 prefill、生成、会话历史复用和连续请求调度。

| 合同项 | 设置 |
|---|---|
| 模型 / Profile / 并发 | DeepSeek-V4-Flash-0731 / prose-v1 / C64 |
| Seed / temperature / thinking | 42 / 0 / false |
| 输出 | 每请求 exact target |
| 预热 / 正式派发 / 最大排空 / 冷却 | 30 / 120 / 120 / 10 s |
| 语料 | 组织 inferoptim-bench 的 `prose/suite.jsonl` |

评测使用组织 [inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)，部署方式见其 [quickstart](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。本次测试的 profile、runner 和语料版本如下：

```text
profile: 6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0
runner:  6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392
suite:   51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c
```

## 运行实现

| 配置项 | 设置 |
|---|---|
| 并行 | **TP4 / DP1 / EP4**，PP1 |
| MoE | FlashInfer 内嵌 B12X + 进程内 TP4/EP4 适配 |
| 专家通信 | `allgather_reducescatter` |
| 投机 / 采样 | DSpark K2 / batch-sharded sampling |
| 调度 | TunableDecodeFirstScheduler，解码优先 |
| Runner 容量 / 实际调度预算 | 8192 / **4096 tokens** |
| 调度 interval / long-prefill threshold | 1 / 0 |
| CUDA Graph | FULL_AND_PIECEWISE，prefill capture 8192 |
| 前缀保留间隔 | 1024 |
| AllReduce | NCCL Simple，min/max channels = 16 |
| SM120 workspace | 512MiB |

TP4/EP4 适配保留原专家映射、shared MLP 和单次归约语义，并覆盖 B12X 的预热路径。解码优先调度器在原生异步调度前排列 prefill/decode，空闲边界加载固定控制文件，将每步实际预算设为4096，runner仍保留8192容量。编译和通信参数对应此次测量的完整组合，没有把组合结果拆成各项独立收益。

## 软件与独立环境

Python 3.12、CUDA 13.0、vLLM 0.34.0、PyTorch 2.14.0+cu130、FlashInfer 0.7.3、Triton 3.8.0。B12X 来自 `flashinfer.experimental.b12x`，不是另行替换成其他 B12X 版本。

以下命令在 `4-Prose文本推理/` 内运行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r environment/requirements.txt
.venv/bin/python -I tools/prepare_runtime.py --apply
```

准备工具安装 B12X 兼容 shim，应用128→512MiB workspace修改，并核对源码 SHA256。TP4/EP4 启动校验13项原生源码。模型使用官方 `deepseek-ai/DeepSeek-V4-Flash-0731` 权重。

## 启动当前最好配置

```bash
export PROSE_PYTHON="$PWD/.venv/bin/python"
export MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731
export GPU_IDS=0,1,2,3  # 替换为自己获分配的四张物理卡
export PORT=18007

python3 tools/serve_best.py --dry-run
python3 tools/serve_best.py --execute
```

默认 dry-run 只生成计划，不探测 GPU、不启动服务。显式执行后校验专用环境、原生源码、端口和所选四卡，在新运行目录生成便携 overlay、调度控制文件及独立编译缓存，再以前台方式启动。不停止任何已有服务。

原始 `tp4_ep_bootstrap.py` 保存实验时的 runtime 路径；公开入口只在本次运行目录中重定位这一行，并记录原始与重定位后 hash，原生13项源码校验保持不变。`PROSE_RUN_DIR` 可指定新的绝对路径，已存在路径拒绝覆盖。认证可通过自己的 `MODEL_API_KEY` 设置，凭据不写入回执。

`run-tp4ep.py` 和 `start.sh` 原样保存实验配置；部署使用上面的入口，由环境变量指定自己的路径、四卡和认证。

## 提交 Prose 评测

```bash
# 在自己的终端设置 BENCH_URL、BENCH_API_TOKEN；模型有认证时另设 MODEL_API_KEY。
python3 tools/bench_remote.py --model-url https://YOUR-MODEL-ENDPOINT/v1
python3 tools/bench_remote.py \
  --model-url https://YOUR-MODEL-ENDPOINT/v1 \
  --out results/prose-c64-new --execute
```

模型地址需从评测机可达。默认输出计划，`--execute` 提交一次并保存收据、结果和逐请求账本。本次记录的 `continuous_usage=false`，服务开启了 usage 与 prompt-details。

## CPU 复算与检查

```bash
python3 tools/audit_result.py \
  archive/task7/results/prose-c64-20261130/tp4-ep4-k2-simple16/official/prose-v1
python3 tools/verify_best.py
python3 -I -S -B tools/test_public_tools.py
python3 -I -S -B tools/test_best_entry.py
```

`audit_result.py` 逐条检查正式与非正式请求。由于本轮有1条预热超时，它会输出复算成绩并返回非零；`verify_best.py` 核对本次记录的390条正式成功、窗口计数、完整吞吐及这条预热失败。

## 文件结构

```text
configs/best.json                 当前配置摘要
best-result.json                  窗口/完整请求成绩与资格边界
tools/                           环境准备、当前配置启动、评测、证据复算
environment/requirements.txt     精确依赖清单
archive/task7/work/              原始启动、TP4EP、调度及验证源码
archive/task7/installed-source/  固定原生依赖、shim和workspace补丁
archive/task7/stock-source/      workspace修改前源码
archive/task7/results/           当前最好测量与组件/质量证据
docs/progress.*                  当前结果图和源数据
```
