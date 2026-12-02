# DeepInfer 八卡 DeepSeek-V4.1-Flash 推理优化

这是本仓库第六个项目。与前五个基于 DeepSeek-V4-Flash-0731 / vLLM 的四卡项目不同，本项目使用 DeepSeek-V4.1-Flash-1017、8 × NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120、PCIe、无 NVLink）和 DeepInfer 上游固定提交 78f57c13f6425ab99d86fa1d9240c90bc69418dd。这里保存我们自写的在线服务、评测脚本、启动配置和原始聚合结果。权重、密钥、虚拟环境及运行日志均不入库。

## C64 在线结果

评测为组织 inferoptim-bench 的 synthetic-v1：并发 64、名义输入 4096 tokens、输出 1024 tokens、零共享前缀、30 秒预热、120 秒测量、120 秒排空。实际 prompt 加上 chat 模板，结果平均 ISL 为 4127。评测 profile SHA256 为 827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf，runner SHA256 为 6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392。服务使用 Attention DP8 / MoE EP8、NCCL MoE、nextn=0、YoCo compact 保留 140 tokens、prefill batch 上限 8192。

| 配置 | 输出 tok/s | 成功 | TTFT p90 | Decode TPS p90 |
|---|---:|---:|---:|---:|
| 8192 重复基线 | 1140.41 | 128/128 | 6.93 s | 18.81 |
| 4096 batch | 1127.90 | 128/128 | 7.61 s | 18.55 |
| 8192、关闭每步输出打印 | **1146.30** | **128/128** | 7.10 s | 18.79 |

最高值只是**单轮观察值**，比 1140.41 重复基线高约 0.52%，尚无足够重复轮次和质量验证证明稳定提升。结果保存在 results/ 对应运行目录；公开 JSON 中模型 URL、解析地址和认证字段已脱敏，核心工作负载与性能数值保留。其中还有 Cake/NCCL、nextn、YoCo、16384 batch 的对照。输出吞吐指成功请求的输出 tokens 除以正式请求从首个 dispatch 到最后一个结束的墙钟时间，包含排空尾部。result.json 的 output_tps_window 和 cache_hit 为 null，不能冒充固定 120 秒窗口吞吐或实测零缓存命中率。

上游约 6000 prefill tok/s/GPU 的离线参考与在线输出 tok/s 不同口径。我们尚未完成官方 SM120 离线 benchmark 的复现，也没有同口径 SOTA 证据。

## 运行资产

- [环境快照](configs/environment.json) 记录服务器上安装的包版本、DeepInfer 与子模块提交、模型配置和权重索引的 SHA256，以及八卡 PCIe / NUMA 拓扑。
- [C64 启动配置快照](configs/c64-8192-quiet.json) 记录最高单轮对应的引擎参数和环境变量。启动入口为 [serve.sh](serve.sh)。
- [评测归档](results/) 保存九轮 C64。每轮的 plan.json、benchmark.json 和 result.json 记录评测计划、评测器指纹和聚合结果。config.toml、runner.json 和 requests.jsonl 保留评测器配置与逐请求计时、tokens、HTTP 状态和错误类别。公开副本将服务端点替换为本地地址，重编号会话，并移除认证信息和错误正文。run-status.json 分别记录任务状态和测量有效性。
- [4096 冒烟](results/local-4096-smoke-20261202.jsonl)与 [8192 冒烟](results/local-8192-quiet-smoke-20261202.jsonl)记录本地并发流式检查，每次八个请求。

## 自写源码与上游版本

- src/online_server.py：FastAPI/OpenAI SSE 网关，把请求 round-robin 分到八个 DeepInfer rank，转发逐 token 事件和 usage。仅实现 synthetic-v1 所需的 chat completion 子集；当前版本移除了每个 engine step 的输出数量日志。
- serve.sh：NCCL、nextn0、YoCo140 的当前启动配置，从环境变量读取模型目录和 API 密钥。服务器的基线启动配置使用相同参数。
- build.sh 与 smoke.sh：固定 SM120 环境中的上游构建和离线冒烟入口。
- bench/bench_remote.py：调用组织评测服务，保存结果，认证信息从环境变量读取。
- bench/local_service_check.py：本地流式接口、usage 和并发冒烟；不是正式吞吐分数。
- bench/matched_offline.py：实际完成 token 的离线诊断脚本，尚未产出可宣称的官方复现分数。

上游 DeepInfer 源码保持原样，不将 481 MB 构建树复制入库。恢复时检出上游提交 78f57c13f6425ab99d86fa1d9240c90bc69418dd 并初始化子模块；服务器使用的 DeepGEMM-sm120 子模块为 b64107f2b9599ca76445b7f62eedf66bae1d095b。依赖与许可证见根目录 THIRD_PARTY.md。

## 继续开发

在授权的八卡 SM120 主机上安装 Python 3.12、CUDA 13、上游要求的依赖，并从官方渠道取得模型权重；模型目录只读。示例以仓库根目录为当前目录：

    PROJECT="$PWD/6-DeepInfer八卡推理优化"
    mkdir -p "$PROJECT/src"
    git clone https://github.com/deepseek-ai/DeepInfer.git "$PROJECT/src/DeepInfer"
    git -C "$PROJECT/src/DeepInfer" checkout 78f57c13f6425ab99d86fa1d9240c90bc69418dd
    git -C "$PROJECT/src/DeepInfer" submodule update --init --recursive
    export DEEPINFER_HF_MODEL_DIR=/absolute/read-only/path/DeepSeek-V4.1-Flash-1017
    # 从私有 secret store 注入 MODEL_API_KEY，不写入仓库或 shell 历史；该网关要求设置它，否则将失去认证检查。
    bash "$PROJECT/build.sh"
    bash "$PROJECT/serve.sh"

服务默认只绑定 127.0.0.1:18081。远程评测需自行配置受控隧道。服务先完成八个 rank ready 和本地冒烟，再提交官方 C64；不要把未就绪当作高并发性能差。bench_remote.py 需要 BENCH_URL、BENCH_API_TOKEN、MODEL_URL、MODEL_API_KEY 环境变量。默认运行 synthetic-v1，可用 --profiles 选择评测服务提供的其他负载。逐请求归档包含计时和用量，可与聚合结果交叉核对。

后续工作：同配置至少三轮重复、YoCo 输出质量对照、GPU/CPU profiler 分解 MoE 通信与服务开销、上游离线匹配复现、与公开结果同口径比较。只有吞吐、延迟、成功率和质量都匹配后才讨论超越 SOTA。
