# DeepSeek V4 Flash：四卡 C128 长历史推理

本目录保存 DeepSeek-V4-Flash-0731 在四张 RTX PRO 6000 Blackwell 96GB 上的 C128 推理优化代码、正式结果和同一份 token 语料。最高有效记录为 **3,044.50 output tok/s**，256 条正式请求全部成功。

这是长历史前缀复用场景的整批吞吐。每条请求输入 **131,072 tokens**，其中 **126,976 cached + 4,096 new**，输出 **1,024 tokens**；128 个独立历史，各发送两次请求。计时从首条正式请求发出，到最后一条正式请求结束，包含 TTFT、排队、处理新输入、decode 和尾部排空。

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

原始记录位于 `results/20261115T150822Z-f37ad671/`，含逐请求记录、工作负载 manifest、计数审计、测量源码快照和恢复配置。`fixed-contract-audit.json` 全项通过。上述成绩不能与零缓存 C64 的固定 120 秒窗口、单流 decode 速度直接比较；它也不表示世界纪录或完整模型质量评测结论。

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

模型使用官方 `deepseek-ai/DeepSeek-V4-Flash-0731`，权重不随源码发布。原始模型元数据 hash 保存在服务 `combination.json`；请核对模型版本及 tokenizer，不要混用 V4.1 或其他量化权重。

## 优化路径

服务采用 TP1 / DP4 / EP4 / PP1，每个 DP rank 最多 32 条序列。主要组合如下：

- DSpark K4，greedy draft，非自适应验证；whole-decode CUDA Graph，最大 160 tokens。
- FP8 KV 与 indexer KV，block size 256，prefix cache，96GiB native host KV offload。
- packed FP8 dispatch / AllGather，B12X dynamic MoE，BF16 ReduceScatter；按加载专家的归属映射路由。
- 源码固定的可变 query metadata、零 query 路径与 DBO 输入对齐，保持图重放时的真实长度。
- 跨 DP rank 的 phase/cohort admission，在 KV 分配前控制新 prefill，完整处理 4K suffix。
- 重用 gather、draft context、MHC 辅助工作区；FC1 register epilogue 融合量化及写回。
- 本地 GPU memory utilization 0.88，max batched tokens 8576；NCCL Simple、16 channels。

入口 `runtime/patches/balanced_k4_packet_20261115/launch.sh` 通过 `runtime/sitecustomize.py` 和 worker-extension 链组合以上实现。不能只取这个 launcher；依赖目录和 source-pins、generation manifests、启动门控数据也需要保留。补丁作用于独立进程，不需要覆盖安装包原文件。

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

需要 Linux、Docker、NVIDIA Container Toolkit，以及可用的四张 RTX PRO 6000 Blackwell。 `--shm-size=448g` 是 tmpfs 容量上限，不会立即占用448GiB，但宿主机及容器内存额度必须满足以上实际余量；不要以16GiB shared memory启动，也不要为适应小内存而改变96GiB/rank配置。镜像配方使用 `nvidia/cuda:13.0.0-devel-ubuntu24.04`，安装系统 Python3.12/开发头文件和构建工具，校验固定 vLLM wheel 的 SHA 后按归档 requirements lock 安装。版本锁、overlay源码和结果记录不会被安装过程覆盖。`container/dependency-sources/` 另保存49份实际native依赖源码；构建时在新镜像venv内按 `dependency-manifest.json` 恢复并校验原字节，之后启动再次逐项校验。这些native源码全部匹配对应distribution RECORD的stock hash，其中38份vLLM源码另匹配固定官方wheel；若安装源码既非stock也非记录的目标SHA，构建拒绝覆盖。原有source-pins/generation守卫不变，不能用删除SHA检查绕过不兼容版本。

**容器配方尚未构建或验证 GPU 可移植性。** 发布前的 CPU 检查只确认归档完整、原成绩算分和 launcher 参数/环境解析；在其他主机得到同样吞吐仍需实际验证。如果官方基础镜像 tag、固定 wheel 或依赖索引不可获取，构建会失败，不会自动替换到其他版本。

在本目录执行：

```bash
# 只读检查归档：全部 SOURCE-MANIFEST SHA、81 个恢复源码 SHA、
# 256 条正式记录、计时、缓存计数及完整 token 语料；不探测 GPU。
bash container/prepare_container.sh --check
python3 -I container/verify_capacity.py

# 显式构建；需要联网和足够磁盘空间。此步骤不启动推理服务。
bash container/prepare_container.sh --build

# 默认是 dry-run，打印完整 argv / 允许的环境；不启动服务、不探测 GPU。
docker run --rm zou-c128:be47189f3
```

选择确实空闲、且你有权使用的四张物理卡。以下以物理 GPU0–3 为例；Docker 只向容器暴露所选四卡，容器内 CUDA 使用逻辑0–3。launcher 要求容器内仅能看到四张卡且显存空闲，不会停止其他服务。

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

`--execute` 在任何 GPU 探测和模型初始化前，先用标准库读取 Linux `MemAvailable`、所有可见 v1/v2 memory cgroup 祖先的 limit/current、独立 tmpfs `/dev/shm` 可用容量，以及结果/编译缓存文件系统至少32GiB可用空间；容量不足直接退出，不分配测试内存、不修改挂载。检查只反映启动瞬间的容量，无法为共享宿主机预留内存。

`--execute` 仅在提供的 canonical Docker 容器内生效；离开容器会拒绝启动。服务在容器内绑定 `0.0.0.0`，上面的宿主机端口只发布到 `127.0.0.1`。请保留这个 loopback 端口映射。无需改原来硬编码 GPU4–7 的 `launch.sh`，新 launcher 不执行它：从归档 `command.txt` 读取 argv，静态解析四层已归档环境赋值并与 `combination.json` 核对，然后执行原 vLLM wrapper，由 wrapper 添加原 scheduler。

每次启动新建 `results/published-runs/时间-随机ID/`，记录 `launch.json`、argv、runtime 版本、归档审计及 `service.log`。启动不会覆盖原正式结果。可用下列命令查看日志：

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

原生成输入共 704 条可用记录，SHA256 为 `1a35ed507496ed114acebfdbbe10ae26378565ad00c1080236fc58e4d03da421`，当时存于 `/tmp/swebench_all.jsonl`，现已不在服务器。尚未追溯到精确的公开下载 URL/revision，因此不能把任意 SWE-bench 下载文件当作该输入。对正式成绩的复测请使用已发布的固定 token 语料。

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

runner 先准备每个历史，并在与正式 suffix 不重合的请求上预热 decode；随后以 C128 开始发送，并在请求完成时补充到总共 256 条。新 run 自动保存正式窗口、失败、逐请求 usage/cache evidence、请求 hash 与测量源码快照。不要将历史准备时间加进正式窗口，也不要丢弃正式尾部。

新结果的严格计数审计也在容器内执行；将 `NEW_RUN` 替换为 runner 输出的目录名：

```bash
docker exec zou-c128 \
  /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -I \
  /home/zoujiarui/aiinfra/task3/scripts/audit_fixed_c128_result.py \
  /home/zoujiarui/aiinfra/task3/results/NEW_RUN \
  --reference /home/zoujiarui/aiinfra/task3/results/20261115T150822Z-f37ad671
```

容器保持原 canonical 路径与原合同字节，因此严格 auditor 的 corpus_path、完整 manifest 及 measurement source hash 比较无需放宽。若自行改合同、token 语料或测量源码，这些检查会失败，不能继续沿用原成绩的直接对比口径。

一次有效结果要求 256/256 成功、每条真实输入/缓存/输出计数吻合、prompt hash 一致、完整窗口结束。模型输出质量、数值误差和实际 kernel 激活需另外验证；局部 gate 和吞吐审计各有边界。所有失败和未晋级候选应保留。
