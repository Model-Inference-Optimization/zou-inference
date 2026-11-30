# DeepSeek V4 Flash：四卡 Synthetic C64 推理

本项目保存 DeepSeek-V4-Flash-0731 在4张 RTX PRO6000 Blackwell96GB上的 Synthetic C64 推理优化实现与正式结果。当前可重复记录的120秒窗口输出吞吐为 **2361.225tok/s（两轮均值）**，实际输入4100tokens、输出1024tokens、缓存命中0。

|轮次|120秒窗口tok/s|含排空完整请求tok/s|正式成功/失败|
|---|---:|---:|---:|
|1|2364.9083|2357.7757|312/0|
|2|2357.5417|2378.4647|319/0|

窗口计量和完整请求计量都从原始requests.jsonl复算。窗口吞吐是120秒内成功请求的window_out_tokens总和/120；完整吞吐是成功输出tokens总和/首请求至末请求完成的墙钟。二者都不是单请求decode速度。目标5000tok/s仍未达到。

## 测量设置

采用组织bench的 `synthetic-v1`：C64、continuoususage、warmup30秒、正式窗口120秒、排空上限120秒、cooldown10秒；exact输出、temperature0、thinkingfalse、seed42、无意图共享前缀。profile字段标4096，但实际tokenizer/模板后的输入是4100，成绩按逐请求实际usage确认。

固定profileSHA：
`827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf`

固定runnerSHA：
`6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392`

评测源码在组织私有仓库 [Model-Inference-Optimization/inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)，同事取得该仓库或现有服务权限后，按其 [使用说明](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md) 使用。这里只提供评测客户端，不重复打包组织 bench。

可先在仓库根目录复算两份已发布账本，不联网或启动模型：

```bash
python3 -I -S -B 3-Synthetic吞吐优化/container/audit_result.py 3-Synthetic吞吐优化/source/work/results/cohort30s-001/synthetic-c64-01
python3 -I -S -B 3-Synthetic吞吐优化/container/audit_result.py 3-Synthetic吞吐优化/source/work/results/cohort30s-001/synthetic-c64-02
```

公开客户端会保存全部可取得的工件；任务失败、结果无效、缺件、任意正式/预热请求失败或实际 4100/1024/cache0 与计数不符，均以非零状态退出。成功时保存 `accounting-verified.json`。对应 CPU 回归可运行 `python3 -I -S -B 3-Synthetic吞吐优化/container/test_audit_result.py`。

原正式结果位于 `source/work/results/cohort30s-001/synthetic-c64-{01,02}/`。每轮保留result、runner输出、逐请求、日志、HTML、图、TOML、benchmarkmetadata共8项，以及artifact-manifest、profile、终态和指标。`runner.json`是结果，不是官方runner源；离线重测需要取得上述SHA对应的组织runner，不能另写脚本后称同口径。

## 运行组合

服务采用 TP1/DP4/EP4/PP1，DSparkK4greedydraft，FP8KV/indexerKV、B12XMoE、DBO；seq32、batched8576、context327680、GPUutil.88。NCCLSimple8channels；decodeCUDAgraph最多32请求/160tokens，prefill使用已有eager路径。

主要实现包括：

- 跨DP的phase/cohortadmission，在KV分配前控制新prefill，保持完整4Ksuffix；cohort年龄上限30秒。
- 源FP8量化与packetAllGatherV，按本地专家归属映射路由，BF16ReduceScatter；图内通信与sharedexpert重叠。
- 实际query长度的ragged图元数据与mixedconsensus，DBO输入/tokenmap对齐与zeroquery处理。
- stream隔离的FullTileattention、gather/draftcontext/mHC辅助workspace复用。
- B12XFC1registerepilogue融合量化和写回，保留原权重与FC2数学。

这是一套源码组合，不能仅复制launcher。worker入口为 `balanced_k4_packet_20261115.extension.BalancedK4PacketWorkerExtension`，scheduler为 `cohort_window.scheduler.ExtendedCohortScheduler`；全部传递依赖与sourcepins见清单。

## 版本

|组件|版本|
|---|---|
|vLLM|0.34.0rc1.dev302+gbe47189f3|
|commit|be47189f37f6162991366ff6b91539f6e9d1f432|
|PyTorch/CUDA|2.14.0+cu130 /13.0|
|B12X|1.5.1|
|FlashInfer|0.7.3|
|Triton|3.8.0|
|Transformers/Tokenizers|5.22.2 /0.23.3|

使用 `runtime/metadata/` 中wheelmetadata、readiness与requirementslock恢复独立环境。固定vLLMwheel：

```text
https://wheels.vllm.ai/be47189f37f6162991366ff6b91539f6e9d1f432/vllm-0.34.0rc1.dev302%2Bgbe47189f3-cp38-abi3-manylinux_2_28_x86_64.whl
sha256 d0750e03054efef10f10d9e0d5ac1d730b085011587bec2947a5d9507d892c80
```

模型权重独立提供，必须是DeepSeek-V4-Flash-0731。源码与元数据不包含权重、整venv、编译cache或认证文件。

## 源码布局

```text
source/work/configs/cohort30s-001.json     # 正式配置及白名单环境
source/work/runtime/sitecustomize.py      # 原始启动/路径重定位入口
source/work/runtime/reference_bootstrap.py
source/work/runtime/patches/              # 完整运行所需源码及核验数据
source/work/references/                   # 运行所需有限gate与搬迁证据
source/work/results/cohort30s-001/         # 两轮正式数据
source/work/scripts/                      # 原始启动、提交、审计实现
source/dependency-sources/                # 实际核验的上游源码快照
runtime/metadata/                        # wheel和依赖锁，不含venv本体
```

SOURCE-MANIFEST应覆盖上述每个文件。原runtime会在加载Python/JSON时重写原task4字面路径，不能搬目录后直接启动。推荐沿用仓库c128项目的固定wheel容器环境，在独立容器内保持canonical挂载：

```text
工作根 /home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127
venv /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3
模型 /home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731
```

宿主机源码可在任意位置；容器只暴露物理GPU0–3。原始研究源码hash保持，缓存/日志/新结果写独立运行目录。容器或路径适配仍需实际启动、完整数值/canary和正式压测验证，本次只读发布审计不代表新容器GPU可移植性验收。

### 构建与启动

先按仓库 `2-高并发推理/README.md` 构建固定基础镜像 `zou-c128:be47189f3`，再在本目录构建：

```bash
python3 -I container/verify_capacity.py
docker build -f container/Dockerfile -t zou-synthetic:be47189f3 .
# 默认仅解析锁定配置并打印计划，不启动服务、不查询 GPU。
docker run --rm zou-synthetic:be47189f3
```

Synthetic 镜像复制本项目源码，并在**新镜像**中按 `container/dependency-manifest.json` 恢复49份归档的native依赖原字节，再逐一核对SHA；不修改宿主机环境。这些native源码全部与归档环境对应distribution RECORD的stock hash一致；38份vLLM源码还与固定官方wheel原字节一致。overlay 的 source-pins 与 generation 守卫保持不变，不能删掉检查或替换版本后沿用原成绩。此容器配方尚未构建或完成 GPU 可移植性验收。

锁定的 `cohort30s-001.json` **没有启用 native CPU KV offload**，因此不分配C128的384GiB host KV。这个项目仍要求启动瞬间物理 `MemAvailable` 和所有可见memory cgroup祖先剩余至少64GiB，独立tmpfs `/dev/shm` 剩余至少8GiB，结果/编译缓存盘至少32GiB。示例16GiB shared memory仅适用于本Synthetic配置，不能套用到启用96GiB/rank host KV的C128/AgentX。启动器同时核对原始官方模型 `config.json`、`generation_config.json`、`model.safetensors.index.json` 的SHA。标准库preflight在GPU探测和模型初始化前执行，容量不足即停止；它不分配内存、不改变挂载，也不是内存预留。

只暴露四张有使用权的空闲物理卡；以下示例为物理 GPU 0–3，CUDA 在容器内使用逻辑 0–3。启动器要求恰好四卡、显存空闲和端口可用，不停止其他工作：

```bash
MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731
docker run -d --name zou-synthetic \
  --gpus '"device=0,1,2,3"' --shm-size=16g \
  -p 127.0.0.1:18011:18011 \
  --mount "type=bind,src=${MODEL_DIR},dst=/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731,readonly" \
  zou-synthetic:be47189f3 --execute

docker logs zou-synthetic
curl -f http://127.0.0.1:18011/health
```

`container/launch.py` 从 SHA 锁定的原 `cohort30s-001.json` 读取 argv 与白名单环境，保持全部性能参数和 canonical 源码路径。只将服务 host 改为容器内 `0.0.0.0`、允许参数化端口，并将日志、profile、编译 cache、phase 协调和临时 IPC 写入新的 run-id 目录；系统 Python 头文件路径改为容器提供的位置。原 launcher 的 `taskset -c0-95` 不执行，使用容器默认 CPU affinity。这些部署差异全部写入新 `launch.json`，不会覆盖原正式结果。

新结果在 `results/published-runs/<run-id>/`，新 cache 在 `runtime/cache/published-runs/<run-id>/`。可用 `--run-id` 指定未使用过的名称。模型端口可用 `--port` 参数化，宿主机映射需一起修改；内部端口 29611/29612 保持原值。容器停止/删除前保存可写层结果：

```bash
docker exec zou-synthetic sh -c 'tail -n 80 /home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127/results/published-runs/*/service.log'
docker cp zou-synthetic:/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127/results ./synthetic-results
```

## 组织 bench 重测

`tools/bench_remote.py` 是已有官方服务的远程提交客户端，不是离线 runner。默认 dry-run 只生成固定 Synthetic C64 提交计划，不联网、不读凭据：

```bash
python3 tools/bench_remote.py --model-url https://YOUR-MODEL-ENDPOINT/v1
```

实际执行需已有组织 bench 使用权限，以及 bench 可以访问的模型端点。凭据由操作者在自己的环境提供，勿写入源码或公开结果；将 `BENCH_URL`、`BENCH_API_TOKEN`、可选 `MODEL_API_KEY` 设置好后：

```bash
python3 tools/bench_remote.py \
  --model-url https://YOUR-MODEL-ENDPOINT/v1 \
  --out ./new-results/synthetic-c64-01 --execute
```

客户端锁定 profile SHA、C64、seed 42、continuous usage，提交前检查同端点活动任务；先持久化提交意图，再仅发送一次 POST。POST 超时后须人工检查远程任务，不能盲目重试。每次结果目录必须全新，保留失败终态和八份原始 artifact，凭据字段与已知 token 进行脱敏并保存源/落盘 SHA。返回 runner/profile/assets 不符即停止接受成绩。

原 `source/work/scripts/bench_c64.py` 保留历史协议来源，其中私密 auth 路径和 tunnel 发现不用于新工具；认证文件未收集。正式前完成服务健康、数值/canary验证；正式后复算 `requests.jsonl` 的120秒窗口、完整请求、实际 4100 输入/1024 输出/cache0 和失败率。客户端不以 profile 名义4096替代实际 token 计数，也不自动声明吞吐有效。官方 SHA 对应 runner 源未在本次已审查目录定位，离线部署该 runner 仍需由组织提供。

## 负结果与限制

后续Hummingprequant两轮2346.48/2282.73，Hummingsinglepacket两轮2307.35/2244.23，均未超过选定基线，未作为本目录SOTA。算子微测提速不等于正式120秒提速，源码gate的局部数值容差也不等于完整模型质量评测。

本项目成绩属于Synthetic/C64无缓存场景。它不能与C128长历史缓存复用、AgentX/Prose、单流decode或其它并发档直接比较，也不声明世界纪录。
