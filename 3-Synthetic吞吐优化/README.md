# Synthetic 吞吐优化：零缓存 C64

DeepSeek-V4-Flash-0731 在 **4 × RTX PRO 6000 Blackwell 96GB** 上的固定输入输出吞吐优化。工作负载为 `synthetic-v1`、C64，实际输入 **4,100 tokens**、输出 **1,024 tokens**、缓存命中 **0**。两轮 120 秒窗口输出吞吐均值为 **2,361.225 tok/s**。

## 实验进展

![配置与吞吐随实验时间的变化](docs/progress.svg)

| 实验时间（北京时间） | 阶段配置 | 120 秒窗口输出吞吐 / tok/s |
|---|---|---:|
| 11-27 18:32 | [5 秒 cohort](docs/measurements/baseline-004/synthetic-c64-01/result.json) | 2,158.33 |
| 11-28 02:17 | [10 秒 cohort](docs/measurements/cohort10s-nooffload-001/synthetic-c64-01/result.json) | 2,220.27 |
| 11-28 03:03 | [30 秒 cohort](source/work/results/cohort30s-001/synthetic-c64-01/result.json) | 2,361.23 |

图中按实验时间排列阶段，节点标注对应配置。图表数据见 [progress.json](docs/progress.json)，原始记录见表内链接。

## Bench 测什么

`synthetic-v1` 测试**持续并发、完整新输入下的生成吞吐**。runner 按固定种子合成文本请求，各请求通过隔离机制保持独立；模板与分词后的实际输入为 **4,100 tokens**，实际输出固定 **1,024 tokens**。C64 表示最多 64 条请求在途，请求完成后继续补发。

此负载每条请求都处理新的输入，正式 usage 中 cached tokens 为 0。它持续制造 prefill 与 decode 混合批，适合观察 cohort admission、投机验证、MoE 批形、跨 rank 同步与通信重叠的效果。

```text
预热 30 秒 → 正式窗口 120 秒（C64 持续补发） → 排空，最多 120 秒 → 冷却 10 秒
                           ↓
              4,100 新输入 → 1,024 输出 → 下一请求
```

| 指标 | 计算与含义 |
|---|---|
| 窗口输出吞吐 | 截止前收到的成功输出 tokens / 120 秒，衡量持续服务的输出能力 |
| 完整请求吞吐 | 这一批全部成功输出 / 首请求至末请求完成的墙钟，包含尾部排空 |
| TTFT 均值 / P95 | 调度等待与 prefill 对首字延迟的影响 |
| TPOT | 并发生成期间的每 token 延迟，观察 batch 与等待策略的取舍 |
| 实际 usage | 逐条核对 4,100 输入、1,024 输出与零缓存命中 |

Profile 的输入参数为 4,096，最终计数采用模板处理后的 **4,100 实际 tokens**。评测由组织 [inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench) 服务执行，本项目提供提交客户端、服务源码与原始结果。

## 测量结果

| 轮次 | 120 秒窗口吞吐 / tok/s | 完整请求吞吐 / tok/s | 正式请求成功数 |
|---|---:|---:|---:|
| 1 | 2,364.908333 | 2,357.7757 | 312 / 312 |
| 2 | 2,357.541667 | 2,378.4647 | 319 / 319 |

窗口吞吐按 `sum(window_out_tokens) / 120` 复算；完整请求吞吐按成功输出总量除以首个正式请求派发至最后一条结束的墙钟时间。Profile 的输入参数为 4,096，模板与 tokenizer 处理后的逐请求实际 usage 为 **4,100**。

原始数据位于 `source/work/results/cohort30s-001/synthetic-c64-{01,02}/`。每轮包含请求记录、汇总、runner 日志、HTML 报告、配置及工件 SHA256。

## 执行与调度

### TP1 / DP4 / EP4

四个 DP rank 分担请求，MoE 通过 EP 执行。每 rank 最大 32 条序列、8,576 batched tokens。DSpark K4 使用 greedy draft，decode CUDA Graph 覆盖最多 32 请求、160 验证行，prefill 使用 eager 路径。

FP8 packet dispatch / AllGatherV 根据本地专家归属映射 token，专家计算使用 B12X，结果经 BF16 ReduceScatter 汇合。图内通信与 shared expert 计算重叠；FC1 register epilogue 融合量化及写回。

### Cohort prefill admission

`ExtendedCohortScheduler` 在 KV 分配前协调各 rank 的 prefill，保持每条请求完整的 4K 新输入处理。cohort 年龄上限设为 **30 秒**，在持续请求到达时控制新 prefill 与 decode 的混合节奏。

调度入口为 `cohort_window.scheduler.ExtendedCohortScheduler`；worker 入口为 `balanced_k4_packet_20261115.extension.BalancedK4PacketWorkerExtension`。

### 图元数据与工作区

Ragged query metadata 使用真实 query 长度，mixed consensus、zero-query 路径和 DBO token-map 对齐保持批次元数据一致。FullTile attention 按 stream 隔离；gather、draft context 和 mHC 辅助工作区复用，减少中间分配。

## 优化手段与实测效果

| 改动 | 作用机制 | 实测效果 |
|---|---|---|
| TP1/DP4/EP4 + K4 | DP 分担请求，EP 处理专家，投机解码减少目标模型逐 token 步数 | 固定负载 5 秒 cohort 基线 **2,158.33 tok/s** |
| 10 秒 cohort、NCCL 8、关闭 CPU KV | 调整新 prefill 准入节奏与通信配置，移除本负载中的可选主机缓存层 | 四轮窗口均值 **2,220.27 tok/s** |
| cohort 10→30 秒 | 为不同 rank 的新 prefill 提供更长的组批机会，改善 mixed 批次推进 | 两轮窗口均值 **2,361.225 tok/s**，比上述四轮均值提高 **6.35%** |
| packet/FC1/metadata 组合 | FP8 dispatch、BF16 combine、FC1 量化写回、真实 query 长度与工作区复用 | 构成这些阶段共同使用的计算与通信路径 |

10 秒四轮的平均 TTFT 为 **3.149 秒**，30 秒两轮为 **3.907 秒**；TPOT 均值由约 **20.46ms 降至 18.80ms**。更充分的合批提高持续生成效率，同时增加首字等待。两组完整请求吞吐均值分别为 **2,245.17** 与 **2,368.12 tok/s**，均包含排空。

相对本轮 5 秒基线，30 秒配置的窗口吞吐提高 **9.40%**。各阶段原始汇总与配置见 [进展数据](docs/progress.json) 的 source 链接。

## 关键参数

| 参数 | 配置 |
|---|---|
| 并行 | TP1 / DP4 / EP4 / PP1 |
| 最大模型长度 | 327,680 |
| 每 rank 序列数 / batched tokens | 32 / 8,576 |
| GPU memory utilization | 0.88 |
| KV / indexer KV | FP8 / FP8；block 256 |
| 投机解码 | DSpark K4、greedy draft |
| CUDA Graph | FULL_DECODE_ONLY；32 请求 / 160 行 |
| DBO 阈值 | decode 256 / prefill 256 |
| NCCL | Simple；8 channels |
| Cohort 年龄上限 | 30 s |
| CPU KV offload | 关闭 |

完整配置及环境变量在 `source/work/configs/cohort30s-001.json`。

## 软件环境

| 组件 | 版本 |
|---|---|
| Python / CUDA | 3.12 / 13.0 |
| vLLM | `0.34.0rc1.dev302+gbe47189f3` |
| vLLM commit | `be47189f37f6162991366ff6b91539f6e9d1f432` |
| PyTorch | 2.14.0+cu130 |
| FlashInfer / B12X | 0.7.3 / 1.5.1 |
| Triton | 3.8.0 |
| Transformers / Tokenizers | 5.22.2 / 0.23.3 |

`runtime/metadata/` 保存 wheel 元数据、环境检查记录及 requirements lock。镜像继承 [高并发项目](../2-高并发推理/README.md) 的固定 runtime，再按本项目依赖清单恢复和核对 49 份 native 源码。

## 构建与启动

在仓库根目录执行：

```bash
bash 2-高并发推理/container/prepare_container.sh --build
docker build -f 3-Synthetic吞吐优化/container/Dockerfile \
  -t zou-synthetic:be47189f3 3-Synthetic吞吐优化

docker run --rm zou-synthetic:be47189f3
```

默认输出配置与启动计划。模型使用官方 `deepseek-ai/DeepSeek-V4-Flash-0731`，将本机权重目录挂入容器：

```bash
MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731

docker run -d --name zou-synthetic \
  --gpus '"device=0,1,2,3"' --shm-size=16g \
  -p 127.0.0.1:18011:18011 \
  --mount "type=bind,src=${MODEL_DIR},dst=/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731,readonly" \
  zou-synthetic:be47189f3 --execute

docker logs -f zou-synthetic
```

另开终端检查服务：

```bash
curl -f http://127.0.0.1:18011/health
```

启动器读取固定配置，设置容器内监听地址、端口、新运行目录和编译缓存。容器内部保持以下路径：

```text
工程：/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127
环境：/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3
模型：/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731
```

新运行写入 `results/published-runs/<run-id>/`，保存 `launch.json` 和服务日志；编译缓存、IPC 与 phase 协调文件按本次运行隔离。原脚本的 `taskset -c0-95` 由容器默认 CPU affinity 替代，部署调整记录在 `launch.json`。端口可通过 `--port` 指定，内部通信端口为 29611/29612。

```bash
docker cp zou-synthetic:/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127/results ./synthetic-results
```

## Synthetic 评测

评测使用组织 [inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)，服务部署与访问方式见其 [quickstart](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。

| 测量参数 | 设置 |
|---|---|
| Profile / 并发 | synthetic-v1 / C64 |
| 实际输入 / 输出 | 4,100 / 1,024 tokens |
| 缓存 | 无意图共享前缀；实际命中 0 |
| Seed / temperature / thinking | 42 / 0 / false |
| 输出与 usage | exact target；continuous usage |
| 预热 / 正式窗口 / 排空 / 冷却 | 30 / 120 / 120 / 10 s |

在终端中设置 `BENCH_URL`、`BENCH_API_TOKEN` 和评测机可达的模型地址；模型启用认证时提供 `MODEL_API_KEY`。以下命令在仓库根目录执行：

```bash
python3 3-Synthetic吞吐优化/container/bench_remote.py \
  --model-url https://YOUR-MODEL-ENDPOINT/v1

python3 3-Synthetic吞吐优化/container/bench_remote.py \
  --model-url https://YOUR-MODEL-ENDPOINT/v1 \
  --out ./synthetic-c64-run --execute
```

默认输出提交计划，`--execute` 提交并采集结果。客户端核对 profile、runner 与计量参数，保存提交记录、八份评测产物及文件指纹。

```text
profile SHA256: 827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf
runner SHA256: 6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392
```

## 原始结果复算

在仓库根目录执行：

```bash
python3 -I -S -B 3-Synthetic吞吐优化/container/audit_result.py \
  3-Synthetic吞吐优化/source/work/results/cohort30s-001/synthetic-c64-01
python3 -I -S -B 3-Synthetic吞吐优化/container/audit_result.py \
  3-Synthetic吞吐优化/source/work/results/cohort30s-001/synthetic-c64-02
```

工具逐条核对输入、输出、缓存、窗口计数及完整批次墙钟；客户端对新结果执行同一检查并保存 `accounting-verified.json`。CPU 回归入口为 `container/test_audit_result.py`。

## 源码结构

```text
source/work/configs/                  完整服务配置
source/work/runtime/patches/          scheduler、worker、通信与算子实现
source/work/runtime/sitecustomize.py  启动 hook 与路径适配
source/work/references/               数值测试、源码指纹及运行依赖记录
source/work/results/cohort30s-001/    两轮正式结果
source/dependency-sources/            对应上游源码快照
runtime/metadata/                    requirements lock 与 wheel 元数据
container/                           镜像、公开启动入口、客户端与复算工具
```

镜像配方的构建与 GPU 性能复测在目标主机执行；源码和原始结果校验可直接在 CPU 上运行。

## 代码与实验归档

[实验记录](实验记录/README.md) 补充保存候选配置、算子和通信实现、评测脚本、正式结果、失败记录及性能分析。文件清单带源文件与发布文件 SHA256，可在 CPU 上核验。最佳配置仍使用本文的构建与启动入口。
