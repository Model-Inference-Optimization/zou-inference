# Prose：DeepSeek V4 Flash 四卡推理

本项目保存四张 RTX PRO 6000 Blackwell 上 **DeepSeek-V4-Flash-0731 / Prose C64** 的最好完整请求吞吐配置，以及固定窗口计数完整的对照记录。

| 记录 | 完整请求吞吐 | 120 秒窗口吞吐 | 正式成功 / 失败 | 缓存证据 |
|---|---:|---:|---:|---|
| TP4 + B12X + DSpark K2 + batch-sharded sampling | **762.34 tok/s** | 未知 | 323 / 0 | cache usage 未返回，不能称零缓存 |
| DP4 / EP4 算子组合的可审核窗口记录 | 584.21 tok/s | **542.79 tok/s** | 261 / 0 | token 加权命中率 71.26% |

762.34 来自 `95,238 output tokens / 124.928093277s`，分母包含首个正式请求发出至最后一个正式请求结束的 TTFT、排队、decode 和排空。固定窗口指标对应 `output_tps_window`，该轮为 null。原 runner 明确将缺少 cutoff usage 的窗口指标保留为 `null`。它使用 C64 请求上限，实际时间平均并发为 52.52。

最佳完整请求记录的 64 条非正式请求也全部成功。另一次同配置独立测量得到 **760.43 tok/s，322/322 正式请求成功**。这些属于历史观测，不同主机的结果需要按同一配置复测。窗口对照的 Prose 五档通过；该服务的后续 AgentX C64 曾 OOM，相关失败诊断随原件保留，该记录的范围是 Prose 五档。

## 内容

```text
4-Prose文本推理/
  tools/                         # 独立环境准备、公开服务入口、压测提交、原始结果审计
  archive/task7/                 # 最佳完整请求配置、原始记录和安装源码补丁
  archive/audited-window-task4/   # 最高完整窗口记录、算子源码、启动链及数值门控
```

最佳记录：`archive/task7/results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1/`，job ID `82ad8c1d27284a21873a638ba5bccefe`。近似复测记录：`archive/task7/results/agentx-deepgemm-isolation-synthetic-prose-c64-seed42/prose-v1/`。

## 软件与改动

| 组件 | 最佳完整请求配置 |
|---|---|
| GPU | 4× RTX PRO 6000 Blackwell 96GB |
| Python | 3.12 |
| vLLM | 0.34.0 |
| PyTorch | 2.14.0+cu130 |
| FlashInfer | 0.7.3 |
| Triton | 3.8.0 |
| 并行 | TP4 / PP1 / DP1 |
| MoE | FlashInfer 内嵌 B12X |
| 投机解码 | DSpark K2，batch-sharded sampling |

此处 B12X 由一个兼容入口加载 `flashinfer.experimental.b12x`，并非 C128 项目的独立 B12X1.5.1。源码在 `archive/task7/installed-source/b12x/__init__.py`。另一个必需改动是 SM120 DSV4 FlashInfer workspace 从 128MiB 增至 **512MiB**，完整默认 CUDA Graph 才能捕获。stock 与安装后文件都保留，运行时准备工具只接受这两个精确 hash，不按漂移的行号猜测。

原环境的 3,604 个 vLLM Python 文件对照 wheel RECORD，仅上述 workspace 文件改变。相关 FlashInfer 源文件对照 RECORD 未发现实验代码漂移；完整依赖 freeze 在 `archive/task7/results/baseline-v034/packages.txt`。没有发布虚拟环境、编译缓存或权重。

## 独立环境安装

在 Linux/CUDA13 的专用环境中准备。下面命令会安装依赖；不要对共享 venv 执行。软件包下载地址、依赖分发和本机驱动支持仍需在使用时确认，本发布未重新安装或运行 GPU。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r archive/task7/results/baseline-v034/packages.txt

# 默认只检查；明确 --apply 才在这个独立 venv 写入兼容 shim 和 workspace 源码。
.venv/bin/python -I tools/prepare_runtime.py --apply
```

准备工具拒绝历史共享 `.venv`、`task3/runtime/venvs`、`task7/runtime` 及指向这些目录的软链接，避免误装进仍在使用的环境。

模型为官方 `deepseek-ai/DeepSeek-V4-Flash-0731`，权重自行放置，禁止替换为 V4.1 或其他模型版本。源码不下载权重。

## 启动服务

启动入口不读取原账号的密钥文件，不停止现有服务。当前入口仅允许物理 GPU 0、1、2、3，拒绝重复编号；设置完成后先看 dry-run：

```bash
export PROSE_PYTHON="$PWD/.venv/bin/python"
export MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731
export GPU_IDS=0,1,2,3
export PORT=18007
# 可选：PROSE_RUN_DIR 指向不存在的绝对路径；默认在 results/ 下新建每次运行目录。
# 可选：在自己的终端设置 MODEL_API_KEY；不要提交到仓库。

bash tools/serve.sh --dry-run
bash tools/serve.sh --execute
```

服务只绑定 `127.0.0.1`；dry-run 只打印命令，不调用 Python 环境检查或 GPU 工具。明确 `--execute` 后检查所选四卡的显存与计算进程、端口空闲状态，沿用原 TP4、B12X、DSpark K2 和 batch-sharded sampling。未知参数会直接拒绝。原归档启动脚本固定使用 GPU4–7 并读取私人 key 文件，仅作历史来源，不要直接运行。新启动入口以白名单环境执行检查和服务，隔离继承的 B12X、vLLM、NCCL、torch、Triton 与 Python 启动调参。每次执行使用新的运行目录与独立编译缓存，保存 `launch.json` 中的实际命令、非敏感环境以及 `runtime-check.txt`；API key 不写入这些回执。编译缓存为新目录，首次编译时间需要重新等待。

## Prose 测量设置

评测源码在组织私有仓库 [Model-Inference-Optimization/inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)，同事取得仓库或现有服务权限后，按其 [使用说明](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md) 准备评测。这里不重复发布组织 bench 的 runner 和语料，实际版本指纹见下文。

负载包含多轮角色对话、续写、文档问答、改写、翻译和头脑风暴，输入和输出长度变化。历史最高轮的正式实际输入为 **302–48,704 tokens**，输出为 **141–1,800 tokens**，所有输出均满足该条请求的 exact target。它不是固定 4100/1024 的 Synthetic。

- Profile：`prose-v1`，SHA256 `6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0`
- Runner SHA256：`6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392`
- 组织 bench 的 `prose/suite.jsonl` SHA256：`51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c`
- C64、seed42、warmup30s、measure120s、drain120s、cooldown10s、temperature0、thinking=false、exact output。

测评由已有组织 benchmark 服务执行。发布的 `tools/bench_remote.py` 是可检查的提交/结果采集客户端，**不包含远端 runner 和语料实现**；没有该服务或精确 runner/assets，就不能声称本地等价重现。Profile/settings JSON 不能代替压测源码和素材。

默认 dry-run 不联网、不读密钥：

```bash
python3 tools/bench_remote.py --model-url http://127.0.0.1:18007/v1
```

正式提交需要你自己的 `BENCH_URL`、`BENCH_API_TOKEN`，以及 benchmark 服务能访问的模型 URL；loopback URL 仅在压测端和模型同主机时可用。认证凭据只放当前终端环境，仓库不包含原组织 token、模型 key 或隧道配置。

```bash
python3 tools/bench_remote.py \
  --model-url https://YOUR-REACHABLE-ENDPOINT/v1 \
  --out results/prose-c64-new \
  --execute
```

客户端先验证 URL 不含账号、query 或 fragment；提交前核对 profile hash，结果取回后核对 profile/runner/assets hash。POST 前写入 `submission-intent.json`，只提交一次；若请求超时或收据不明，先检查远端任务，不能盲目重试。`--out` 必须是新的目录。所有终态都会先采集可用工件；只有 `completed`、`valid=true` 且逐请求记录审计通过才成功退出。失败、取消、缺失或无效结果均非零退出，保留已采集内容，不自动重试 POST。

所有收据与下载工件在落盘前替换当前 `BENCH_API_TOKEN`、`MODEL_API_KEY` 的字节值，并写入 `artifacts-manifest.json`，分别记录原始响应与脱敏后文件的 SHA256 和字节数；文件因脱敏变化时会明确标记。不要把脱敏后的 hash 当成原始响应 hash。profile/runner/assets 变化时保留工件并报告不可直接比较。加 `--continuous-usage` 可请求连续 usage，以便测量 cutoff 和缓存，但这改变历史最高轮的生效参数，必须记录为新的计数配置，不能回填旧轮的未知值。

## 结果检查

```bash
python3 tools/audit_result.py \
  archive/task7/results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1
```

工具核对固定 profile、runner、assets 与请求合同，从逐请求数据重新算成功数、目标输出、完整请求墙钟、吞吐，并分别判断 cache/cutoff 是否已知。HTTP 200 还必须无 `err/error/error_kind`、`finish=length`、输入/输出 usage 已知、无 overflow 且实际输出等于目标；非正式请求单独检查。无效结果或账本不一致会非零退出，同时输出具体失败字段。历史 runner 未保存独立 SSE `[DONE]` 字段，对应检查以 runner 已记录的字段为准。旧轮 323 条正式请求中 cache usage 全部未知，59 条 cutoff token count 未知，所以窗口吞吐与零缓存均不成立。未知值不能视为 0。

窗口对照原件位于 `archive/audited-window-task4/results/candidate-next-operators-20261121T092213Z-66d32168d14c/prose-all-levels/`，其中 `full-point-accounting.json` 对五个档位逐项核对。C64 的 `65,135 cutoff output / 120s = 542.7916667 tok/s`，缓存 token 为 `2,281,984 / 3,202,166 = 71.2638%`。

该窗口配置还依赖 task4 的完整进程启动链、来源固定的算子/generation manifests 和 task3 nightly runtime。其完整 provenance/source/gate 原件随项目保存用于研究；本项目的可执行简洁入口对应 762.34 的 TP4 最佳完整请求配置，不把两种实现混成一个结果。算子门控与吞吐计数不能替代完整模型质量评测。

CPU 回归测试不联网、不加载模型、不调用真实 GPU 工具：

```bash
python3 -I -S -B tools/test_public_tools.py
```
