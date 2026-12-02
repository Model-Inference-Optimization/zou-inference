# DeepSeek V4 Flash：四卡 C128 长历史推理

12 月 2 日补齐服务器资产与原始运行记录，见 [资产整理](docs/closeout-20261202.md)。

本目录保存 DeepSeek-V4-Flash-0731 在四张 RTX PRO 6000 Blackwell 96GB 上的 C128 推理优化代码、正式结果和同一份 token 语料。最高有效记录为 **3,044.50 output tok/s**，256 条正式请求全部成功。

这是长历史前缀复用场景的整批吞吐。每条请求输入 **131,072 tokens**，其中 **126,976 cached + 4,096 new**，输出 **1,024 tokens**；128 个独立历史，各发送两次请求。计时从首条正式请求发出，到最后一条正式请求结束，包含 TTFT、排队、处理新输入、decode 和尾部排空。

## 实验进展

![配置与吞吐随实验时间的变化](docs/progress.svg)

| 实验时间（北京时间） | 阶段配置 | 完整请求输出吞吐 / tok/s |
|---|---|---:|
| 11-14 06:53 | [DP4 / EP4 · K3](results/20261113T224326Z-2acda2de/summary.json) | 2,316.80 |
| 11-14 19:38 | [执行路径组合](docs/measurements/20261114T112802Z-539e0fe4/summary.json) | 2,414.75 |
| 11-14 23:23 | [phase + workspace](docs/measurements/20261114T151338Z-27b6f4fd/summary.json) | 2,640.82 |
| 11-15 15:28 | [FC1 + packet](docs/measurements/20261115T071743Z-2bff33a3/summary.json) | 2,836.47 |
| 11-15 18:57 | [balanced cohort](docs/measurements/20261115T104651Z-882b0343/summary.json) | 2,999.67 |
| 11-15 23:18 | [K4 · batch 8576](results/20261115T150822Z-f37ad671/summary.json) | 3,044.50 |

图中按实验时间排列阶段，节点标注对应配置。图表数据见 [progress.json](docs/progress.json)，原始记录见表内链接。

## Bench 测什么

这个测点模拟**128 个独立长会话并发续写**。每条会话已有接近 128K 的历史，新的请求携带 **131,072 输入 tokens**，其中 **126,976 tokens 命中该会话自身的历史 KV**，再处理 **4,096 个新输入 tokens**，固定生成 **1,024 tokens**。

128 条历史取自固定的 SWE-bench issue/patch token 语料，各自使用独立的首个 256-token block。每条历史发送两次正式请求，共 **256 条**，并发上限 C128。历史准备和 decode 预热先执行，正式计时从第一条请求发出开始，直到这一批全部排空。

```text
128 条独立历史准备 → decode 预热
                         ↓
C128 正式请求：历史 KV 复用 → 4K 新输入 prefill → 1K 生成
                         ↓
               请求完成后补发，累计 256 条
```

测试覆盖长上下文 KV 容量、CPU KV offload、专家并行通信、混合 prefill/decode 调度和多请求生成效率。其缓存比例由固定合同确定：`126976 / 131072 = 96.875%`。

| 指标 | 计算与含义 |
|---|---|
| 整批输出吞吐 | `256 × 1024 / 完整正式批次墙钟`，覆盖排队、TTFT、生成和排空 |
| TTFT P50 / P95 | 新请求处理历史与 suffix 后的首字等待，包含服务排队 |
| 单请求 decode P50 | 每条请求首末生成间的输出速率，用于观察并发下的用户速度 |
| E2E P50 / P95 | 请求派发到完成的耗时，反映整体响应及长尾 |
| 缓存与请求计数 | 逐条检查实际输入、cached tokens、输出和 prompt hash |

runner 使用 `/v1/completions` 直接提交已保存的 token IDs，固定 corpus SHA256 与请求 manifest。当前 **3,044.50 tok/s** 对应 **262,144 输出 tokens / 86.1042 秒**。

## 结果

| 指标 | 正式记录 |
|---|---:|
| Aggregate output throughput | 3,044.4959568328422 tok/s |
| 完整正式窗口 | 86.10423653598991 s |
| 成功请求 | 256 / 256 |
| 成功输出 token | 262,144 |
| 单请求 decode 速度 P50 | 31.3253 tok/s |
| TTFT P50 / P95 | 5.8272 / 20.5104 s |
| E2E P50 / P95 | 39.6972 / 59.0591 s |

计算：`262144 / 86.10423653598991 = 3044.4959568328422`。

原始记录位于 `results/20261115T150822Z-f37ad671/`，含逐请求记录、工作负载 manifest、计数审计、测量源码快照和恢复配置。`fixed-contract-audit.json` 全项通过。计量采用完整批次墙钟；缓存复用量、输入长度和计时边界见上表。

## 硬件和软件

原实验使用四张 RTX PRO 6000 Blackwell Server Edition，单卡 96GB，驱动 580.173.02。native KV offload 配置为 **96GiB / DP rank，四 rank 共 384GiB**；原生共享区域会实际预触页。启动时要求物理 `MemAvailable` 和每个可见 memory cgroup 祖先的剩余额度至少 **448GiB**（384GiB KV + 64GiB 余量），`/dev/shm` 剩余至少 392GiB。PCIe 拓扑、CPU、内存和 NUMA 配置会影响结果。

| 组件 | 固定版本 |
|---|---|
| Python | 3.12 |
| vLLM | `0.34.0rc1.dev302+gbe47189f3` |
| vLLM commit | `be47189f37f6162991366ff6b91539f6e9d1f432` |
| PyTorch | `2.14.0` |
| FlashInfer | `0.7.3` |
| B12X | `1.5.1` |
| Triton | `3.8.0` |
| CUTLASS DSL | `4.8.0` |
| NCCL cu13 | `2.30.7` |

依赖锁与 wheel 信息在 `runtime/venvs/vllm-nightly-be47189f3-*.json`、`*-requirements.lock.txt`。wheel 下载地址：

```text
https://wheels.vllm.ai/be47189f37f6162991366ff6b91539f6e9d1f432/vllm-0.34.0rc1.dev302%2Bgbe47189f3-cp38-abi3-manylinux_2_28_x86_64.whl
sha256: d0750e03054efef10f10d9e0d5ac1d730b085011587bec2947a5d9507d892c80
```

模型使用官方 `deepseek-ai/DeepSeek-V4-Flash-0731`，权重不随源码发布。模型配置与 tokenizer 指纹保存在服务 `combination.json`。

## 优化路径

服务采用 TP1 / DP4 / EP4 / PP1，每个 DP rank 最多 32 条序列。主要组合如下：

- DSpark K4，greedy draft，非自适应验证；whole-decode CUDA Graph，最大 160 tokens。
- FP8 KV 与 indexer KV，block size 256，prefix cache，96GiB native host KV offload。
- packed FP8 dispatch / AllGather，B12X dynamic MoE，BF16 ReduceScatter；按加载专家的归属映射路由。
- 源码固定的可变 query metadata、零 query 路径与 DBO 输入对齐，保持图重放时的真实长度。
- 跨 DP rank 的 phase/cohort admission，在 KV 分配前控制新 prefill，完整处理 4K suffix。
- 重用 gather、draft context、MHC 辅助工作区；FC1 register epilogue 融合量化及写回。
- 本地 GPU memory utilization 0.88，max batched tokens 8576；NCCL Simple、16 channels。

入口 `runtime/patches/balanced_k4_packet_20261115/launch.sh` 通过 `runtime/sitecustomize.py` 和 worker-extension 链组合以上实现。完整依赖通过 source-pins、generation manifests 与启动检查数据固定。补丁在服务进程内加载。

## 优化手段与实测效果

在相同的 128 条历史、256 条正式请求和 token 合同下，阶段代表成绩由 **2,316.80 提升到 3,044.50 tok/s（+31.41%）**；完整批次墙钟由 **113.1491 秒缩短到 86.1042 秒**。

| 改动 | 实现机制 | 对应阶段与效果 |
|---|---|---|
| FP8 transport + B12X EP | token 按专家归属打包、FP8 AllGather，专家结果经 BF16 ReduceScatter 合并 | 构成 DP4/EP4 的通信与计算基础；K3 阶段为 2,316.80 tok/s |
| execution pipeline | 整合 query 元数据、DBO 输入对齐、zero-query 和工作区生命周期 | 执行路径组合阶段 2,414.75 tok/s |
| phase coordination + workspace reuse | 协调 prefill/decode 阶段，复用 gather、draft context、mHC 辅助缓冲 | 组合阶段 2,640.82 tok/s |
| FC1 register epilogue + packet | 将量化与中间写回融合，减少独立中间处理；在 KV 分配前进行 cohort 准入 | 8,448-token budget 的组合阶段 2,836.47 tok/s |
| balanced cohort | 根据跨 rank 的可执行状态协调 prefill 配额与整段 suffix 推进 | 相同 K3/8,448 配置下记录 2,999.67 tok/s |
| K4 + balanced packet | K4 非自适应验证、160 行 graph，配合 8,576-token budget 和 packet/FC1 路径 | 最终完整批次 3,044.50 tok/s |

这些节点记录的是逐步集成后的整套服务。阶段配置、源码指纹与结果保存在 `docs/measurements/` 及 `results/`，表内成绩可沿进展表链接核对。

## 目录

```text
configs/                         # 原工作负载合同
scripts/                         # 测量、审计、语料和 runtime 准备工具
runtime/sitecustomize.py          # 显式环境开关控制的启动补丁
runtime/patches/                  # 调度、transport、MoE、graph、workspace 等实现与测试
runtime/venvs/*-*.json            # runtime 元数据，不含虚拟环境本体
runtime/venvs/*-requirements.lock.txt
results/20261115T150822Z-f37ad671/ # 正式成绩和逐请求证据
results/controllers/             # 启动所需的算子门控记录
data/swebench-v1/                 # 固定 token 语料与 manifest
```

## 容器部署

启动工具将容器内部固定到原实验的目录结构，保留归档源码和全部内容 hash；宿主机仓库可以放在任意目录。官方模型由用户单独下载后，以只读目录挂入容器。镜像不包含模型权重。

```text
容器 task： /home/zoujiarui/aiinfra/task3
容器 venv： /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3
容器 model：/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731
```

部署需要 Linux、Docker、NVIDIA Container Toolkit 和四张 RTX PRO 6000 Blackwell。镜像基于 `nvidia/cuda:13.0.0-devel-ubuntu24.04`，安装 Python 3.12、开发头文件及构建工具，并按固定 wheel SHA256 和 requirements lock 安装运行环境。

`container/dependency-sources/` 保存 49 份 native 依赖源码；构建时按 `dependency-manifest.json` 恢复原字节并核验，其中 38 份 vLLM 文件匹配固定 wheel。source-pins 和 generation 校验贯穿构建、启动两阶段。

`--shm-size=448g` 设置共享内存容量上限，CPU KV 在运行时实际分配并预触页。宿主机和容器内存额度按 384GiB KV 加 64GiB 余量准备。镜像构建与 GPU 复测在目标机器执行。

在本目录执行：

```bash
# 检查源码、依赖、256 条正式请求与固定 token 语料。
bash container/prepare_container.sh --check
python3 -I container/verify_capacity.py

# 构建固定 runtime 镜像。
bash container/prepare_container.sh --build

# 输出启动计划。
docker run --rm zou-c128:be47189f3
```

以下示例选择物理 GPU 0–3；Docker 将其映射为容器内逻辑 GPU 0–3。启动器检查四卡、显存和端口状态。

```bash
MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731
PHYSICAL_GPUS=0,1,2,3

docker run -d --name zou-c128 \
  --gpus "\"device=${PHYSICAL_GPUS}\"" \
  --shm-size=448g \
  -p 127.0.0.1:8001:8001 \
  --mount "type=bind,src=${MODEL_DIR},dst=/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731,readonly" \
  zou-c128:be47189f3 --execute

docker logs zou-c128
```

`--execute` 在任何 GPU 探测和模型初始化前，先用标准库读取 Linux `MemAvailable`、所有可见 v1/v2 memory cgroup 祖先的 limit/current、独立 tmpfs `/dev/shm` 可用容量，以及结果/编译缓存文件系统至少32GiB可用空间；容量检查在模型与 KV 分配前完成。

容器入口从归档 `command.txt` 读取 argv，解析四层环境赋值并与 `combination.json` 核对，再执行添加原 scheduler 的 vLLM wrapper。服务在容器内绑定 `0.0.0.0`，示例将宿主端口映射至 `127.0.0.1`。

每次启动新建 `results/published-runs/时间-随机ID/`，记录 `launch.json`、argv、runtime 版本、归档审计及 `service.log`。可用下列命令查看日志：

```bash
docker exec zou-c128 sh -c 'tail -n 80 /home/zoujiarui/aiinfra/task3/results/published-runs/*/service.log'
curl -f http://127.0.0.1:8001/health
```

停止或删除容器前先保留新实验结果；示例没有 `--rm`，容器退出时其可写层仍在：

```bash
docker cp zou-c128:/home/zoujiarui/aiinfra/task3/results ./c128-results
```

如需另一个端口，宿主机和容器内端口一起设为同一值，并将 `--port` 传给 launcher，例如 `-p 127.0.0.1:8123:8123 ... --execute --port 8123`。benchmark 的 `--url` 也要对应修改。多个实例需要各自的四张空闲 GPU、容器名和端口。

## 固定语料

原始 token 语料：

```text
data/swebench-v1/independent-c128-isl131072.jsonl
bytes: 78972708
sha256: 060bbc509f7a2a6c4a0f8d1b5b2816fcddb9e52f56187315c618a860705c89cf
```

它包含 128 个历史，每个 131072 tokens。首个 256-token block 在历史之间各不相同；正式请求只复用各自的历史前缀。直接使用这份语料及其 manifest 能保持正式提示词一致。

`prepare_swebench_c128.py` 保存了由真实 issue/patch evidence 生成语料的方法：

```bash
python3 scripts/prepare_swebench_c128.py \
  --source /path/to/swebench_all.jsonl \
  --model /path/to/DeepSeek-V4-Flash-0731 \
  --output /path/to/new-independent-c128-isl131072.jsonl
```

生成输入包含 704 条可用记录，SHA256 为 `1a35ed507496ed114acebfdbbe10ae26378565ad00c1080236fc58e4d03da421`。正式记录使用上述已发布的 token 语料；复测直接读取该文件及其 manifest。

## 测量

确认服务健康后，在同一容器内使用归档测量源码。`-I` 避免测量进程加载服务启动补丁，手动添加 scripts 路径只为加载同目录 `workload.py`：

```bash
docker exec zou-c128 \
  /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -I -c \
  'import sys,runpy; sys.path.insert(0,"/home/zoujiarui/aiinfra/task3/scripts"); sys.argv=["benchmark_c128.py",*sys.argv[1:]]; runpy.run_path("/home/zoujiarui/aiinfra/task3/scripts/benchmark_c128.py",run_name="__main__")' \
  --dp-size 4 \
  --branch-offset 1200 \
  --decode-warmup-tokens 32 \
  --reference-manifest /home/zoujiarui/aiinfra/task3/results/20261113T224326Z-2acda2de/workload-manifest.json
```

runner 先准备每个历史，并在与正式 suffix 不重合的请求上预热 decode；随后以 C128 开始发送，并在请求完成时补充到总共 256 条。新 run 自动保存完整批次计时、逐请求 usage/cache、请求 hash 与测量源码快照。历史准备和 decode 预热在正式计时前完成，排空时间计入正式批次。

新结果的严格计数审计也在容器内执行；将 `NEW_RUN` 替换为 runner 输出的目录名：

```bash
docker exec zou-c128 \
  /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -I \
  /home/zoujiarui/aiinfra/task3/scripts/audit_fixed_c128_result.py \
  /home/zoujiarui/aiinfra/task3/results/NEW_RUN \
  --reference /home/zoujiarui/aiinfra/task3/results/20261115T150822Z-f37ad671
```

容器保持原 canonical 路径与原合同字节，因此严格 auditor 的 corpus_path、完整 manifest 及 measurement source hash 比较无需放宽。检查项包括 corpus 路径、完整 workload manifest 与测量源码 SHA256。

结果检查核对 256 条正式请求、每条输入/缓存/输出计数、prompt hash 和完整批次墙钟。算子数值记录与启动检查数据保存在 `results/controllers/`。
