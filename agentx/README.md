# DeepSeek V4 Flash：四卡 AgentX 长会话推理

本目录保存 DeepSeek-V4-Flash-0731 在四张 RTX PRO 6000 Blackwell 96GB 上的 AgentX 推理优化实现和正式原始结果。历史最高 C64 正式窗口为 **1,379.42 output tok/s**，2,047 条成功、1 次 HTTP 502；完整五档零失败基线的 C64 为 **1,052.69 tok/s**。

这里使用组织 bench 服务的 `agentx-256k-v1`：基于 xbench 的 AgentX 轻量请求回放，测量长历史、多轮、主任务与子任务的服务性能。它不等同于官方 AgentX 任务质量分数，也不是单流 decode 速度或零缓存吞吐。

## 正式结果

| 记录 | C64 窗口 tok/s | 完整请求 tok/s | C64 成功 / 正式失败 / 非正式失败 | 范围 |
|---|---:|---:|---:|---|
| shared admission 6144，interval 8，memory 0.88 | **1,379.4208333** | 1,332.8131589 | 2,047 / 1 / 0 | 历史峰值，保留 HTTP 502 |
| prefill tail priority，interval 8，memory 0.87 | 1,315.7533333 | 1,276.7936245 | 1,911 / 0 / 1 | C64 预热有失败；同套 C32 也有 1 次 HTTP 502 |
| accepted reserve2g baseline | 1,052.6916667 | 1,038.3932077 | 1,656 / 0 / 0 | C1/C4/C8/C32/C64 全部正式与非正式请求成功 |

峰值计算：成功请求在正式截止前到达的 **1,655,305 output tokens / 1,200 s = 1,379.4208333 tok/s**。完整请求吞吐则使用全部 1,847,342 个成功输出 tokens，除以首个正式派发至最后请求结束的完整时间；失败尾部与 drain 均保留。

原始记录分别位于：

```text
results/agentx-peak006-prefillinterval8-sharedadmission6144-20261127/agentx-all-levels-historical/
results/agentx-peak006-prefillinterval8-prefilltail6144-u87-20261127/agentx-all-levels-historical/
results/candidate-cap128-reserve2g-20261123T014437Z-b9b6681e0665/agentx-all-levels/
```

每组保留 runner、逐请求账本、服务配置、8 个正式产物及 hash manifest。峰值那次 `result.valid=true` 表示结果结构与记账可用；它不表示没有失败，零失败验收也未通过。不要截取五档中的成功点重新拼成“整套通过”。

峰值全部并发档：

| C | 窗口 output tok/s | 成功 / 正式失败 | 加权缓存命中 |
|---:|---:|---:|---:|
| 1 | 38.8192 | 47 / 0 | 94.8372% |
| 4 | 89.0333 | 96 / 0 | 95.7620% |
| 8 | 140.5600 | 243 / 0 | 95.2088% |
| 32 | 815.0367 | 1,314 / 0 | 90.5475% |
| 64 | 1,379.4208 | 2,047 / 1 | 90.2886% |

不同并发档会推进不同的会话和请求总体，不能只凭这张表视为完全受控的扩展性实验。

## 硬件和固定软件栈

四张 RTX PRO 6000 Blackwell Server Edition，单卡96GB；原实验驱动580.173.02。模型为官方 `deepseek-ai/DeepSeek-V4-Flash-0731`，不发布权重、虚拟权重或缓存。不能混用 V4.1。

| 组件 | 固定版本 |
|---|---|
| Python | 3.12 |
| vLLM | `0.34.0rc1.dev302+gbe47189f3` |
| vLLM commit | `be47189f37f6162991366ff6b91539f6e9d1f432` |
| PyTorch | 2.14.0 |
| FlashInfer | 0.7.3 |
| B12X | 1.5.1 |
| Triton | 3.8.0 |
| CUTLASS DSL | 4.8.0 |
| NCCL cu13 | 2.30.7 |

完整 requirements lock、wheel metadata 和 readiness 归档在 `runtime/venvs/vllm-nightly-be47189f3-*`，不含虚拟环境本体。模型和96GiB native host KV offload需要充足主机内存，PCIe/NUMA拓扑也会影响性能。

## 实现

服务采用 TP1 / DP4 / EP4 / PP1，每 rank 最多32序列、8,576 batched tokens。使用 DSpark K4 greedy draft、B12X MoE、FP8 KV/indexer KV、block256、native DBO阈值256/256、FULL_DECODE_ONLY CUDA Graph，最大160验证行，NCCL Simple16channels。

在已有 packed FP8 dispatch、BF16 ReduceScatter、K4 graph、FC1 register量化写回、ragged metadata与工作区重用基础上，AgentX加入：

- 根据已观察前缀与各 rank 待计算工作量分配请求；只有实际产生首 token 的前缀才作为复用线索，缓存反馈会失效错误估计。
- 4,096-token间隔的前缀checkpoint与96GiB native hostKV offload，支持会话中途分叉。
- 在混合批中先安排decode和可完成的短缓存命中请求，再将6,144-token ordinary prefill配额分给running/waiting请求；保持native prefill interval8。
- 256MiB indexer单次分配cap与最终KV sizing之前额外2GiB transient reserve，给长历史动态激活留空间。

实际入口不是单个flag：candidate `runtime/candidates/workload_router/sitecustomize.py`先装原bootstrap与workload router；`AgentXTransientReserveWorkerExtension`继承indexer cap和BalancedK4Packet的完整worker链。scheduler的6144配额实现继承shared-running/admission与short-prefill记账。对应源码、测试与pins均需保留。

## 工作负载合同

原正式合同为 C1/C4/C8/C32/C64、seed42、temperature0、thinking=false、think_scale=1、exact输出目标，保留recorded history、primers与subagents。每lane预热10条，预热timeout1800s；每档正式1200s、drain300s、cooldown30s。输入与输出长度随trace变化；缓存率使用实际usage加权，不假定为0。

```text
profile: agentx-256k-v1
profile SHA256: ffaee4ffce903607faa750dd8d0ab93657395e6f12d8d8fe6e04fe517828d004
runner SHA256: 6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392
traces_256k.jsonl SHA256: e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef
agentx.toml SHA256: dbbafe3600433470fd15c3133c940ce66237d6dfc20be209c13624a830e89a7c
parameters SHA256: 38b4480c10f8f6aa85557d68d59b37eb73e0008190ec7531ae61624cda660ae8
full profile fingerprint: c822e70be5e3844fc4b1f5dc2673cc476c81a1315475e6eb30e3e0b98fa192c1
```

## 容器部署

原配置保留原实验路径和四卡编号，是历史证据。不要直接运行其旧物理GPU选择；应由部署层显式选择自己有权使用的四张空闲卡。部署副本需要提供canonical路径：

```text
task4 source: /home/zoujiarui/aiinfra/task4
shared venv:  /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3
model:        /home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731
```

`container/Dockerfile`继承同仓库 `c128/` 的固定runtime镜像，保留task3门控文件，在上述task4 canonical路径复制本项目，模型由用户单独只读挂载。启动不执行旧 `launch_candidate.py`，也不会更新旧docs/state或停止其他服务。源码字节与全部source-pins保持原样；启动层只调整容器host、逻辑卡0–3、端口和新结果目录/工作区generation。

先在仓库根目录构建C128基础镜像，再构建AgentX镜像：

```bash
bash c128/container/prepare_container.sh --build
docker build -f agentx/container/Dockerfile -t zou-agentx:be47189f3 agentx

# 默认CPU-only dry-run：核验本项目SOURCE-MANIFEST、归档配置和已锁源，
# 打印完整argv/env。不探测GPU，不加载模型，不启动服务。
docker run --rm zou-agentx:be47189f3
```

镜像配方尚未在本次发布中实际构建，GPU移植性能也未验证。固定基础镜像和依赖不可用或源hash漂移时会停止；不会自动换版本或删除门控。Docker/NVIDIA Container Toolkit需由运行者准备。

在确认四张物理GPU0–3确实空闲且归自己使用后，显式启动：

```bash
MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731

docker run -d --name zou-agentx \
  --gpus '"device=0,1,2,3"' \
  --shm-size=16g \
  -p 127.0.0.1:8001:8001 \
  --mount "type=bind,src=${MODEL_DIR},dst=/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731,readonly" \
  zou-agentx:be47189f3 --execute

docker logs zou-agentx
curl -f http://127.0.0.1:8001/health
```

Docker只暴露所选四卡，容器内CUDA固定逻辑0–3。launcher要求仅看到4张卡且显存未被占用；检查失败会退出，不会停止别人的进程。此例不会映射或操作物理GPU4–7。服务在容器内监听0.0.0.0，宿主只映射loopback，保留上面的`127.0.0.1`绑定。

每次启动新建 `results/published-runs/时间-随机ID/`，保存launch、完整命令/显式环境、source审计、runtime版本及service.log，不覆盖历史分数。模型挂载元数据需与C128基础镜像内原模型hash吻合。换端口时传`--execute --port 8123`并使用`-p 127.0.0.1:8123:8123`。

退出或删除容器之前保留新证据：

```bash
docker cp zou-agentx:/home/zoujiarui/aiinfra/task4/results ./agentx-results
```

## 使用既有bench服务复测

精确runner和trace资产位于独立bench服务，当前推理服务器账号没有这些文件。`container/bench_remote.py`是标准库远程客户端：读取使用者有权使用的bench服务，先验证profile SHA，显式`--run`才提交；收到结果后再检查runner/trace/TOML和全部合同参数。不发布bench token、模型API Key或private-handoff文件。它不是离线runner。

模型URL必须可由远程bench访问；本机loopback地址通常不能直接交给远程bench。入口的安全代理/可达地址由使用者提供，不应直接把上述未鉴权vLLM端口公开到互联网。

```bash
# 不联网、不读凭据，仅显示完整五档提交计划。
python3 agentx/container/bench_remote.py \
  --model-url https://your-authorized-model-endpoint/v1

# 按自己的既有凭据管理方式向本地进程提供以下环境变量：
# BENCH_URL、BENCH_TOKEN、MODEL_URL、MODEL_API_KEY
# 显式运行，使用新目录；默认full为C1/C4/C8/C32/C64。
python3 agentx/container/bench_remote.py --run --levels full \
  --out ./agentx-bench-new-run
```

可使用`--levels c64`仅测C64，但结果是单档，不能当全五档通过。每档仍保持1200秒与相同warmup/输出/trace合同。客户端只发送一次job POST；若提交响应不明，会保留intent，不能自动重试制造重复压测。完成/失败均拉取所有可用八件套，记录源hash与脱敏后hash；任何缺件、合同变化或失败都会给出非成功退出，不丢弃原始失败。错误字节中只有使用者的凭据会替换为`[REDACTED]`，记录是否发生脱敏。

要完全离线独立运行bench，必须另行取得上方exact runner/资产；任意新runner、600秒窗口或未知cutoff计数不能沿用原正式成绩对比。

## 只读审计

`scripts/audit_full_benchmark_suite.py`提供归档记账分析，`work/peak006-nccl-ab/compare_agentx_official.py`可对照两个完整目录。它们只读取已保存正式账本；保留原manifest的全部八件套可重新核验hash、每点formal/nonmeasured请求、已知usage、exactoutput和窗口/完整分母。

峰值账本检查可以复核数字，但严格零失败验收应当失败：那条HTTP502必须一直保留。全套accepted基线可以用于稳定回归，最高记录用于解释调度吞吐与失败/长尾之间的取舍。吞吐/usage通过不等于模型数值或任务质量等价。

后续新实验应写入新目录，保存全部失败和原始结果，不覆盖这三组历史证据。
