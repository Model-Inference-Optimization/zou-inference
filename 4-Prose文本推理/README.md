# Prose 文本推理：TP4 与批次分片采样

DeepSeek-V4-Flash-0731 在 **4 × RTX PRO 6000 Blackwell 96GB** 上的多轮文本推理优化。采用 vLLM 0.34.0、TP4、FlashInfer 内嵌 B12X、DSpark K2 与 batch-sharded sampling，完整请求输出吞吐为 **762.34 tok/s**。

## 实验进展

![配置与吞吐随实验时间的变化](docs/progress.svg)

| 实验时间（北京时间） | 阶段配置 | 完整请求输出吞吐 / tok/s |
|---|---|---:|
| 11-23 20:42 | [vLLM 0.34 基线](docs/measurements/baseline-v034/result.json) | 543.32 |
| 11-23 22:11 | [DSpark K4](docs/measurements/dspark-k4/result.json) | 621.97 |
| 11-23 23:00 | [K4 + B12X](docs/measurements/dspark-k4-b12x/result.json) | 649.93 |
| 11-24 00:14 | [DSpark K3](docs/measurements/dspark-k3-b12x/result.json) | 705.42 |
| 11-24 05:08 | [DSpark K2](docs/measurements/dspark-k2-b12x/result.json) | 759.84 |
| 11-24 07:06 | [K2 + 分片采样](archive/task7/results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1/result.json) | 762.34 |

图中按实验时间排列阶段，节点标注对应配置。图表数据见 [progress.json](docs/progress.json)，原始记录见表内链接。

## Bench 测什么

`prose-v1` 回放**六类多轮文本服务请求**，保留场景对应的历史、长度和 exact 输出目标。相较固定长度的 Synthetic，它让 prefill 长度、生成长度、会话复用和在途请求分布随场景变化。

| 场景 tag | 请求内容 | 主要系统负载 |
|---|---|---|
| `rp_chat` | 多轮角色对话 | 会话历史复用、连续短请求 |
| `novel_continue` | 长文续写 | 长输入与连续生成 |
| `doc_qa` | 文档问答 | 长文档 prefill、问答生成 |
| `edit_rewrite` | 编辑与改写 | 中长输入、文本重写输出 |
| `translate` | 翻译 | 输入与生成长度的联动 |
| `brainstorm` | 头脑风暴 | 开放生成、输出长度变化 |

本轮实际输入范围为 **302–48,704 tokens**，输出范围为 **141–1,800 tokens**。runner 使用 C64、seed 42、temperature 0、thinking=false，预热 30 秒、正式派发 120 秒、排空最多 120 秒，再冷却 10 秒。

```text
六类会话与文本素材 → 按 profile 混合回放 → C64 持续派发
                                                ↓
                              长短 prefill + 不同长度 decode
                                                ↓
                              逐请求 usage、延迟与场景统计
```

主指标采用**完整请求输出吞吐**：从第一条正式请求派发到最后一条正式请求结束，统计这一批实际输出。最佳轮 **95,238 tokens / 124.9281 秒 = 762.34 tok/s**。同时观察 TTFT、TPOT、E2E 分位数及各场景统计，评估文本服务在变长请求下的效率。

评测使用组织 [inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench) 的 `prose/suite.jsonl`。固定窗口对照与完整请求成绩分别列在后文结果表中。

## 性能结果

| 记录 | 完整请求吞吐 / tok/s | 120 秒窗口吞吐 / tok/s | 正式请求成功数 |
|---|---:|---:|---:|
| TP4、B12X、DSpark K2、batch-sharded sampling | **762.3425** | — | 323 / 323 |
| 同配置独立复测 | 760.43 | — | 322 / 322 |
| DP4 / EP4 窗口对照 | 584.21 | 542.7917 | 261 / 261 |

762.34 记录计算为 **95,238 output tokens / 124.928093277s**。时间从首条正式请求派发起，计至最后一条正式请求结束，包含 TTFT、排队、生成和排空；实际时间平均并发为 **52.52**。

该记录的 cutoff usage 与 cache usage 未完整返回，因此使用完整请求吞吐作为主指标。窗口对照记录保存完整 cutoff 计数，其计算为 **65,135 / 120 = 542.7916667 tok/s**，token 加权缓存命中率为 **71.2638%**。

最佳结果位于 `archive/task7/results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1/`，job ID 为 `82ad8c1d27284a21873a638ba5bccefe`。复测位于 `archive/task7/results/agentx-deepgemm-isolation-synthetic-prose-c64-seed42/prose-v1/`。

## 实现与运行参数

### TP4、DSpark K2 与 batch-sharded sampling

四张卡通过张量并行执行模型，MoE 使用 FlashInfer 内嵌 B12X。DSpark 每步生成 2 个投机 tokens，并启用 `--enable-batch-sharded-sampling`。

Prose 包含多轮角色对话、续写、文档问答、改写、翻译和头脑风暴。正式记录的实际输入范围为 **302–48,704 tokens**，输出为 **141–1,800 tokens**；每条请求按其 exact target 生成。

### SM120 workspace

运行时将 SM120 DSV4 FlashInfer workspace 从 **128MiB 增至 512MiB**，满足默认 CUDA Graph 捕获的空间需求。`tools/prepare_runtime.py` 按源码 SHA256 检查并应用该调整。

B12X 兼容入口从 `flashinfer.experimental.b12x` 导入实现，源码为 `archive/task7/installed-source/b12x/__init__.py`。原安装环境的 3,604 个 vLLM Python 文件与 wheel RECORD 对照，仅 workspace 文件存在修改；对应 FlashInfer 文件匹配 distribution RECORD。

| 配置项 | 设置 |
|---|---|
| 并行 | TP4 / PP1 / DP1 |
| MoE | FlashInfer 内嵌 B12X |
| 投机解码 | DSpark K2 |
| 采样 | batch-sharded sampling |
| SM120 DSV4 workspace | 512MiB |
| 模型服务名称 | deepseek-v4-flash |
| 默认端口 | 18007 |

其余服务参数使用下列固定版本的默认值；完整启动命令由 `tools/serve.sh` 输出并写入新运行目录。

## 优化手段与实测效果

同一 `prose-v1`、seed 42、C64 下，阶段代表成绩由 **543.32 提升到 762.34 tok/s（+40.31%）**。

| 改动 | 作用机制 | 实测效果 |
|---|---|---|
| SM120 workspace 128→512MiB | 为 DSV4 FlashInfer 默认 graph 捕获提供工作空间 | 作为本组 TP4 环境的运行前提 |
| DSpark K4 | 先生成草稿，再由目标模型批量验证多个 tokens | 基线 **543.32→621.97 tok/s** |
| FlashInfer 内嵌 B12X | 调整 MoE 专家计算路径 | K4 组合记录 **649.93 tok/s** |
| K4→K3→K2 | 缩短验证批与草稿链，匹配文本回放的接受长度和实际 batch | **649.93→705.42→759.84 tok/s**；K3→K2 提高 **7.71%** |
| batch-sharded sampling | 四 rank 分摊 DSpark 顺序采样工作 | **759.84→762.34 tok/s（+0.33%）** |

K2 和 K3 的服务快照中，前两个草稿位置接受率相近；K3 第三个位置约 **37.76%**。本组 K2 较短的验证链取得更高吞吐。快照覆盖 Synthetic、Prose 与预热的合计负载，具体逐位置计数见 [K2/K3 对照](archive/task7/分析报告/33-C64-DSpark-K2与K3.md)。

分片采样的这轮差值为 0.33%，同配置独立复测为 **760.43 tok/s**。阶段图记录单轮结果，部署入口保留最高完整请求吞吐配置。

## 软件环境

| 组件 | 版本 |
|---|---|
| Python / CUDA | 3.12 / 13.0 |
| vLLM | 0.34.0 |
| PyTorch | 2.14.0+cu130 |
| FlashInfer | 0.7.3 |
| Triton | 3.8.0 |
| B12X | `flashinfer.experimental.b12x` |

依赖清单位于 `archive/task7/results/baseline-v034/packages.txt`。以下命令均在 `4-Prose文本推理/` 内执行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r archive/task7/results/baseline-v034/packages.txt

.venv/bin/python -I tools/prepare_runtime.py --apply
```

准备工具在独立环境中安装 B12X 兼容入口并核对 workspace 补丁。模型使用官方 `deepseek-ai/DeepSeek-V4-Flash-0731`。

## 启动服务

```bash
export PROSE_PYTHON="$PWD/.venv/bin/python"
export MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731
export GPU_IDS=0,1,2,3
export PORT=18007

bash tools/serve.sh --dry-run
bash tools/serve.sh --execute
```

`--dry-run` 输出完整命令；`--execute` 检查四张卡、端口及运行依赖后以前台方式启动。服务绑定 `127.0.0.1`，默认在 `results/` 下创建独立运行目录；可用 `PROSE_RUN_DIR` 指定新的绝对路径。模型认证可通过 `MODEL_API_KEY` 设置。

启动器隔离继承的调参环境，设置独立编译缓存，每次运行保存 `launch.json`、`runtime-check.txt`、profiles 与编译缓存。首次启动需要等待编译、模型加载和图捕获完成。

另开终端检查服务：

```bash
curl -f http://127.0.0.1:18007/health
```

## Prose 评测

评测使用组织 [inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)，部署与调用见其 [quickstart](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。

| 参数 | 设置 |
|---|---|
| Profile / 并发 | prose-v1 / C64 |
| Seed / temperature / thinking | 42 / 0 / false |
| 输出 | 每请求 exact target |
| 预热 / 正式派发窗口 / 排空 / 冷却 | 30 / 120 / 120 / 10 s |
| 语料 | 组织 bench 的 `prose/suite.jsonl` |

设置 `BENCH_URL`、`BENCH_API_TOKEN`，并提供评测机可达的模型 URL；模型启用认证时设置 `MODEL_API_KEY`。

```bash
python3 tools/bench_remote.py --model-url https://YOUR-MODEL-ENDPOINT/v1

python3 tools/bench_remote.py \
  --model-url https://YOUR-MODEL-ENDPOINT/v1 \
  --out results/prose-c64-new --execute
```

默认输出计划，`--execute` 提交。客户端保存提交记录、原始结果、配置与工件指纹，并核对下列测试版本：

```text
profile SHA256: 6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0
runner SHA256: 6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392
suite.jsonl SHA256: 51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c
```

`--continuous-usage` 可为新测量采集持续 usage，以计算固定窗口指标；该选项会记录在新运行的参数中。

## 原始结果复算

```bash
python3 tools/audit_result.py \
  archive/task7/results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1

python3 -I -S -B tools/test_public_tools.py
```

检查工具逐条核对实际输入、目标输出、结束原因及 usage，复算请求数、完整批次墙钟和吞吐，并报告 cache/cutoff 字段是否完整。固定窗口对照的五档计数位于：

```text
archive/audited-window-task4/results/
  candidate-next-operators-20261121T092213Z-66d32168d14c/
    prose-all-levels/full-point-accounting.json
```

## 源码结构

```text
tools/                         环境准备、服务入口、远程评测客户端、结果复算
archive/task7/                 TP4 最佳配置、依赖修改及原始测量
archive/audited-window-task4/   DP/EP 窗口对照的调度、通信、算子及结果
SOURCE-MANIFEST.json            运行源码与结果文件指纹
tools-manifest.json             部署和测量工具指纹
```

本项目公开启动入口对应 **762.34 tok/s 的 TP4 配置**。DP/EP 窗口对照保留其独立软件栈、启动链和测量文件。环境安装、GPU 数值检查和吞吐复测在目标主机执行，已有结果复算在 CPU 上运行。
