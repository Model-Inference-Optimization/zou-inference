# Prose 文本推理：TP4 / EP4 与 INT8 分块通信

**DeepSeek-V4-Flash-0731** 在 **4 × RTX PRO 6000 Blackwell 96GB** 上，Prose C64 的正式 **120 秒窗口输出吞吐为 958.79 tok/s**。435 条正式请求和 73 条预热请求全部成功；含排空完整请求吞吐为 **969.04 tok/s**。

![当前配置的两种吞吐口径](docs/progress.svg)

## 实测结果

| 指标 | 结果 |
|---|---:|
| 120 秒窗口输出 | 115,055 tokens |
| 窗口输出吞吐 | **958.7917 tok/s** |
| 完整请求输出 / 墙钟 | 128,245 tokens / 132.342102018 s |
| 含排空完整请求吞吐 | **969.0416 tok/s** |
| 正式请求 / 预热请求 | **435/435 / 73/73 成功** |
| 输入 / 缓存 tokens | 5,322,602 / 4,062,976 |
| token 加权缓存命中率 | **76.3344%** |
| 实际输入长度 | 301–48,703 tokens |
| 实际输出长度 | 141–1,800 tokens |
| TTFT P90 / E2E P95 | 4.1770 s / 25.9102 s |

窗口吞吐统计正式截止前收到的输出，除以120秒；完整请求吞吐统计整批输出，除以从首条正式请求派发至最后一条结束的墙钟时间，包含排队、首字等待、生成与排空。该配置完成一次正式测量，尚未复测。

原始[结果](archive/task7/results/prose-c64-20261202/ep4-int8-g8-r1/official/prose-v1/result.json)、[逐请求账本](archive/task7/results/prose-c64-20261202/ep4-int8-g8-r1/official/prose-v1/requests.jsonl)、[测评报告](archive/task7/results/prose-c64-20261202/ep4-int8-g8-r1/official/prose-v1/report.html)与[复算摘要](best-result.json)同时保存。Job：`fabc075709034e89985276022fb1ab94`。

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

## 当前配置

| 配置项 | 设置 |
|---|---|
| 并行 | TP4 / DP1 / EP4，PP1 |
| MoE | FlashInfer 内嵌 B12X + TP4/EP4 适配 |
| 专家通信 | allgather_reducescatter |
| 投机 / 采样 | DSpark K2 / batch-sharded sampling |
| 调度 | 解码优先；runner容量8192，实际预算4096 |
| CUDA Graph | FULL_AND_PIECEWISE；prefill capture8192 |
| 前缀保留间隔 | **4096** |
| 大形状激活归约 | **INT8，8元素分块，M≥1024，宽4096** |
| 小形状激活归约 | 原生 BF16 AllReduce |
| NCCL / workspace | AllReduce Simple16 / 512MiB |

## INT8 通信如何工作

优化作用于注意力 `wo_b` 输出和 `MoERunner` 的最终求和。四个rank先对每8个连续元素的绝对值最大值执行BF16/MAX通信，得到共同尺度，再各自量化到整数[-31,31]。四路INT8/SUM的结果落在[-124,124]，整数累计不溢出，随后反量化为BF16。量化仍会改变数值；权重保持原样。

每个元素传输约1字节整数和0.25字节尺度，相对BF16的2字节减少37.5%的有效负载，并增加一次尺度归约。小消息的额外延迟不划算，因此少于1024行时保留原生路径。4096行组件测量由1.418ms降到0.933ms，约1.52倍；1024行为1.36倍。组件中的最大相对L2误差约3.28%。

运行源码保留实验时命名：`PROSE_FP8_*`、`fp8_bootstrap.py`及组件结果中的`fp8`字段是既有名称。**实际实现由 `sum_op.py` 导入 `int8_transport.py`，传输类型为INT8**；不要据旧名称判断格式。

## 质量与测量检查

长文首部、中部、尾部检索12/12，混合检索、复制和算术探针4/4；CUDA Graph更换输入后各rank输出一致。四条短题与原记录逐字一致3/4，差异是17×23：原记录476，本轮391，正确答案391。探针和组件误差完整保存；尚未做完整语料质量等价评估。

6144预算记录为929.70窗口tok/s，425/426正式请求成功；8192与3072也未超过当前配置。原始失败与各档账本保存在本次[结果目录](archive/task7/results/prose-c64-20261202/)，6144不作为零失败成绩。

## 环境与启动

Python3.12、CUDA13.0、vLLM0.34.0、PyTorch2.14.0+cu130、FlashInfer0.7.3、Triton3.8.0。B12X来自 `flashinfer.experimental.b12x`。以下命令在本项目目录执行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r environment/requirements.txt
.venv/bin/python -I tools/prepare_runtime.py --apply

export PROSE_PYTHON="$PWD/.venv/bin/python"
export MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731
export GPU_IDS=0,1,2,3
export PORT=18007
export MODEL_API_KEY=YOUR_MODEL_SERVICE_KEY

python3 tools/serve_best.py --dry-run
python3 tools/serve_best.py --execute
```

准备工具应用B12X兼容shim与512MiB workspace修改。启动入口核对16项原生源码及完整overlay哈希，在新的运行目录生成调度控制和编译缓存；仅重定位两个bootstrap的环境路径。默认dry-run，`--execute`前核对所选四卡与端口。`GPU_IDS`填写自己获分配的四张卡，`MODEL_API_KEY`使用自己的服务密钥。

## 提交评测与复算

```bash
# 在自己的终端设置 BENCH_URL、BENCH_API_TOKEN、MODEL_API_KEY。
python3 tools/bench_remote.py \
  --model-url https://YOUR-MODEL-ENDPOINT/v1 \
  --out results/prose-c64-new --execute

python3 tools/audit_result.py archive/task7/results/prose-c64-20261202/ep4-int8-g8-r1/official/prose-v1
python3 tools/verify_best.py
python3 -I -S -B tools/test_public_tools.py
python3 -I -S -B tools/test_best_entry.py
```

评测机须能访问模型地址。客户端固定组织bench的profile、runner和语料哈希，保留结果及逐请求账本；本轮使用 `continuous_usage=false`，开启usage和prompt-details。上述CPU检查不启动服务或提交评测。公开启动器的异机GPU重跑尚未完成。

## 文件

```text
configs/best.json                 当前部署配置
best-result.json                  当前结果与计时口径
tools/                           启动、环境准备、评测及CPU核对
environment/requirements.txt     精确依赖
archive/task7/work/              实测INT8快照、TP4EP、调度及原始编排
archive/task7/installed-source/  固定原生依赖、shim与workspace补丁
archive/task7/results/           原始测量、各档失败及质量证据
SOURCE-MANIFEST.json             归档文件哈希
provenance.json                  服务器原件与公开文件的对应关系
```
