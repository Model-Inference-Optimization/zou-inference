# 单流推理：TP4、DSpark K5 与小批验证优化

12 月 2 日补齐服务器资产与原始运行记录，见 [资产整理](docs/closeout-20261202.md)。

DeepSeek-V4-Flash-0731 在 **4 × RTX PRO 6000 Blackwell 96GB** 上的单流推理实现。采用 TP4、DSpark K5，通过 B12X tiny-decode 路由扩展、mHC PDL 和 indexer padding 优化短代码请求的执行路径。

C1、实际输入 **169 tokens**、输出 **512 tokens**、前缀缓存命中增量为 0。六轮完整请求吞吐中位数 **294.50 tok/s**，均值 **293.81 tok/s**，样本变异系数 **0.84%**；传统 TPOT 倒数约 **302.06 tok/s**。

## 实验进展

![配置与吞吐随实验时间的变化](docs/progress.svg)

| 实验时间（北京时间） | 阶段配置 | 完整请求吞吐中位数 / tok/s |
|---|---|---:|
| 11-02 22:48 | [B12X + K5](docs/measurements/perf-stages.json) | 256.83 |
| 11-03 02:18 | [tiny-decode m8](docs/measurements/perf-stages.json) | 267.87 |
| 11-03 04:37 | [mHC PDL](docs/measurements/perf-stages.json) | 271.70 |
| 11-03 15:05 | [indexer N128](docs/measurements/perf-stages.json) | 279.44 |
| 11-04 | [同配置六轮实测](source/task1-agent/outputs/bench/sota-baseline-20261103/control/post-screening-20261103-six-round-a/round_evidence.csv) | 294.50 |

图中按实验时间排列阶段，节点标注对应配置。图表数据见 [progress.json](docs/progress.json)，原始记录见表内链接。

## Bench 测什么

这个测点模拟**一个用户连续生成代码**：客户端每次只保留一条在途请求，收到完整输出后再发下一条。提示词采用固定短代码语料，经当前模型 tokenizer 与模板处理后为 **169 输入 tokens**；每条请求实际生成 **512 tokens**。

测量对象是短输入下的服务响应与持续生成速度，尤其关注投机解码的 draft→target 验证链、MoE 小批 kernel、模型投影与多卡通信。每轮使用 20 条请求，先做 4 秒预热，再连续测 6 轮；temperature 为 0，使用服务端指标核对前缀缓存命中增量为 0。

```text
短代码 prompt → prefill / 首 token → K5 draft → target 验证 → 采样与 SSE 输出
                               ↑               ↓
                               └──── 生成下一步 ─┘
```

| 指标 | 计算与含义 |
|---|---|
| 完整请求吞吐 | 本轮实际输出 tokens / 从首请求派发至最后请求结束的墙钟时间；当前主指标 |
| TTFT | 请求派发至首个非空内容块，反映首字等待 |
| TPOT / decode | 首末内容块间隔除以输出 tokens 减 1；其倒数描述单请求持续生成速度 |
| 投机接受率 | 接受的草稿 token / 提交的草稿 token，用于分析 K 值及文本对验证效率的影响 |
| 轮间变化 | 六轮吞吐的中位数、均值与 CV，观察同一配置的运行波动 |

完整请求吞吐包含每条请求的 prefill、TTFT、生成及排空。采用此语料时，**294.50 tok/s 是完整请求吞吐中位数，302.06 tok/s 是传统 TPOT 倒数**。正式结果、语料与 matrix runner 均随本项目提供。

## 优化手段与实测效果

| 改动 | 作用位置与机制 | 实测观察 |
|---|---|---|
| tiny-decode m4→m8 | K5 验证对应 m=6；由 M16 动态 tile 转入按 `m × topk = 36` 路由槽组织的 tiny kernel | 同一 session 对照 **253.65→267.87 tok/s，+5.61%** |
| mHC PDL | 在 mHC 执行链启用 programmatic dependent launch，调整相邻 kernel 的依赖与启动 | 同一 session 对照 **269.60→271.695 tok/s，+0.78%**，接近约 1% 的轮间变化 |
| indexer N64→N128 | 对 BF16 `weights_proj` 补零并保留有效输出，改变 GEMM tile 对齐形状 | 与当次锚点相比 **268.465→279.44 tok/s，+4.09%**；局部投影微测约 **35.2→15.2μs** |
| 同配置状态复核 | 保持 tiny-decode、PDL 和 N128，重新记录运行状态 | 六轮完整请求吞吐中位 **294.50 tok/s**、均值 **293.81 tok/s** |

前两类对照及 N128 的轮次数据见 [perf-stages.json](docs/measurements/perf-stages.json)。后续的 294.50 对应同配置运行状态观测；源码保持相同，相关分析见 `037-runtime-state-drift/diagnosis.md`。

## 优化实现

### B12X tiny-decode：m4 → m8

DSpark K5 的目标验证包含小批 token 行。将 B12X tiny-decode 的合法形状及调度范围从 `m ≤ 4` 扩至 `m ≤ 8`，使该形状进入 tiny-decode 路径。

```diff
--- b12x/moe/_shared/kernels/tiny_decode.py
+++ b12x/moe/_shared/kernels/tiny_decode.py
@@
-        if m < 1 or m > 4:
-            raise ValueError("tiny_decode supports 1 <= m <= 4")
+        if m < 1 or m > 8:
+            raise ValueError("tiny_decode supports 1 <= m <= 8")
--- b12x/moe/fused_moe/_impl.py
+++ b12x/moe/fused_moe/_impl.py
@@
-        1 <= num_tokens <= 4
+        1 <= num_tokens <= 8
```

### mHC PDL 与 indexer N128

启动时设置 `B12X_MHC_PDL=1`。`patch_n128/sitecustomize.py` 对 indexer `weights_proj` 执行 N64→128 零填充，并在后续处理中保留有效输出维度，以调整投影计算的 kernel 形状。两项实现随服务进程加载。

源码入口为 `source/task1-agent/patch_n128/`、`source/task1-agent/scripts/start-b12x-n128pad.sh`；所用依赖文件保存于 `source/dependency-sources/`。

## 运行参数

| 参数 | 设置 |
|---|---|
| 并行 | TP4 |
| MoE | B12X |
| 投机解码 | DSpark K5 |
| KV / indexer KV | FP8 / FP8 |
| 最大模型长度 | 163,840 |
| GPU memory utilization | 0.90 |
| CUDA Graph capture size | 1,536 |
| mHC | `B12X_MHC_PDL=1` |
| indexer projection | N64→128 padding |
| 服务名称 / 默认端口 | deepseek-v4-flash / 8012 |

CUDA Graph 的 1,536 上限同时覆盖短 prompt prefill。启动器沿用历史 argv；归档 manifest 记录 batched tokens 为 8,192，其他未显式设置的选项按固定版本解析。实际命令与环境写入每次运行的 `identity.json`。

## 软件环境

| 组件 | 版本 |
|---|---|
| 系统 / Python | Linux x86_64 / 3.12.3 |
| GPU | RTX PRO 6000 Blackwell Server Edition，SM120 |
| 原测驱动 / CUDA | 580.173.02 / 13.0 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.32.0 |
| B12X | 1.5.1 |
| FlashInfer | 0.7.0.post1 |
| Triton | 3.7.1 |
| Transformers / Tokenizers | 5.19.0 / 0.23.3 |

以下命令均在 `1-单流推理/` 内执行。准备 Python 3.12、CUDA 13 开发工具链和 Python 开发头文件，创建独立环境：

```bash
python3.12 -m venv .venv-single-stream
.venv-single-stream/bin/python -m pip install --upgrade pip
.venv-single-stream/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cu130 'torch==2.13.0'
.venv-single-stream/bin/python -m pip install \
  'vllm[b12x]==0.32.0' 'b12x==1.5.1' \
  'flashinfer-python==0.7.0.post1' 'triton==3.7.1' \
  'transformers==5.19.0' 'tokenizers==0.23.3'
.venv-single-stream/bin/python -m pip check
```

## 应用 tiny-decode 补丁

`tools/apply_m8_patch.py` 按补丁前后 SHA256 核对两个文件，再进行唯一字符串替换；已匹配目标文件时报告 `already_patched`。

```bash
python3 -I -S -B tools/apply_m8_patch.py \
  --python "$PWD/.venv-single-stream/bin/python" --check
python3 -I -S -B tools/apply_m8_patch.py \
  --python "$PWD/.venv-single-stream/bin/python"
```

| 文件 | 补丁前 SHA256 | 补丁后 SHA256 |
|---|---|---|
| `tiny_decode.py` | `39893d9c8241136cd92a197358d721448e0a12846cb6c72327c5e663b96df3db` | `d0c67d706e02a5624df3ce7d58abb8d0c6e60ff40ac3acdf84cb12e4fc79e6ea` |
| `_impl.py` | `fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e` | `dfaa551a00443a3a94dacc3ca6052c48ea718ac50551a1c339c38feb9c579b78` |

原始备份位于 `source/task1-agent/archive/tiny_decode.py.anchor.bak` 和 `impl.py.anchor.bak`。安装文件与上述版本不一致时，工具输出具体差异。

## 启动服务

使用参数化入口 `tools/launch.py`。归档 shell 脚本保留实验时的路径与设备编号，新的部署由该入口设置模型、GPU、端口和输出目录。

```bash
python3 -I -S -B tools/verify_archive.py --bundle-root "$PWD"

export PROJECT_ROOT="$PWD"
export MODEL=/absolute/path/to/DeepSeek-V4-Flash-0731
export RUN_DIR="$PROJECT_ROOT/runs/single-stream-$(date -u +%Y%m%dT%H%M%SZ)"
export PORT=8012
export VENV_PYTHON="$PROJECT_ROOT/.venv-single-stream/bin/python"

python3 -I -S -B tools/launch.py \
  --bundle-root "$PROJECT_ROOT" --model "$MODEL" --python "$VENV_PYTHON" \
  --gpus 0,1,2,3 --port "$PORT" --run-dir "$RUN_DIR"

python3 -I -S -B tools/launch.py \
  --bundle-root "$PROJECT_ROOT" --model "$MODEL" --python "$VENV_PYTHON" \
  --gpus 0,1,2,3 --port "$PORT" --run-dir "$RUN_DIR" --execute
```

默认输出启动计划，`--execute` 在检查 GPU 0–3 与端口后启动进程。启动器核对模型配置、tokenizer、依赖源码和 N128 hook，在新运行目录保存 `identity.json`、`launch-receipt.json`、`service.log` 与 profiles。

```bash
tail -n 80 "$RUN_DIR/service.log"
curl -f "http://127.0.0.1:$PORT/health"
```

模型加载与 CUDA Graph 捕获完成、健康检查通过后，执行下列测量。

## 短代码锚点测量

`prepare_benchmark.py` 读取本次启动的 identity，生成使用原语料和测量参数的 `anchor.json`，更新端口、模型路径、监控设备及文件指纹。

```bash
python3 -I -S -B tools/prepare_benchmark.py \
  --bundle-root "$PROJECT_ROOT" --run-dir "$RUN_DIR" --model "$MODEL" \
  --gpus 0,1,2,3 --port "$PORT" --plan

.venv-single-stream/bin/python source/task1-agent/matrix/matrix_run.py \
  --config "$RUN_DIR/anchor.json" --out "$RUN_DIR/anchor" --run

.venv-single-stream/bin/python source/task1-agent/matrix/report_campaign.py \
  "$RUN_DIR/anchor" --out-report "$RUN_DIR/anchor-report"
```

| 测量项 | 设置 |
|---|---|
| 语料 / 实际输入 / 输出 | 原短代码 prompt / 169 / 512 tokens |
| 并发与到达 | C1，closed-loop |
| Temperature | 0 |
| 预热 | 1 轮、4 秒 |
| 正式轮次 | 6 轮，每轮 20 请求 |
| 提交上限 / 请求超时 | 300 / 180 s |
| 测点静默间隔 | 3 s |
| 缓存核对 | 服务 prefix hit 指标增量为 0 |
| 请求格式 | `legacy_anchor_payload=true` |

300 秒为提交上限，每轮按 20 条请求结束，实际约 35 秒。runner 生成逐请求 usage、SSE、监控、测点配置和报告。模型及依赖指纹来自启动时的文件快照，保存在该轮 identity 与 run metadata 中。

## 六轮结果与复算

完整请求吞吐为 `sum(successful completion_tokens) / raw.wall_duration_s`，包含首个请求派发后的 TTFT、生成及排空。每轮输出总量为 10,240 tokens。

| 轮次 | 墙钟时间 / s | 完整请求吞吐 / tok/s | TTFT 均值 / ms |
|---:|---:|---:|---:|
| 1 | 34.798721431 | 294.263684955 | 50.724 |
| 2 | 34.489036223 | 296.905948134 | 50.398 |
| 3 | 35.021256739 | 292.393847437 | 50.457 |
| 4 | 34.743663036 | 294.730005567 | 50.172 |
| 5 | 34.727738927 | 294.865151501 | 50.058 |
| 6 | 35.348093866 | 289.690302363 | 50.590 |

六轮均值 **293.8081566595**、中位数 **294.4968452607 tok/s**。传统 decode 指标按每请求 `TPOT=(t_end-t_first)/(N-1)` 计算，轮内及跨轮平均后取倒数，约 **302.0621 tok/s**。

原件保存在 `source/task1-agent/outputs/bench/sota-baseline-20261103/control/post-screening-20261103-six-round-a/`。同一软件栈后续复测约 275–279 tok/s，运行状态差异分析见 `source/task1-agent/outputs/reports/037-runtime-state-drift/diagnosis.md`。测量定义与归档说明见 [MEASUREMENT.md](MEASUREMENT.md)。

## 文件结构

```text
source/task1-agent/             启动脚本、N128 hook、matrix runner、语料和原始结果
source/dependency-sources/      对应依赖源码快照
provenance.json                版本与依赖文件指纹
tools/apply_m8_patch.py         tiny-decode 补丁核对与应用
tools/launch.py                 参数化服务入口
tools/prepare_benchmark.py      新测量配置生成
tools/verify_archive.py         源码与六轮结果检查
```

18 项依赖源码 pin、原 matrix 核心文件及模型配置指纹由校验工具核对。完整模型质量与 GPU 数值测试随具体变更单独执行。

归档增补与有效口径见 [2026-12-02 原始证据补充](docs/closeout-20261202.md)，逐文件来源见 [增补清单](docs/closeout-20261202-manifest.json)。
