# 运行状态漂移诊断：2026-11-03

原配置未改、服务未重启的情况下，原始 169 输入 token /512 输出 token 单流锚点出现可复测的新状态。新六轮窗口吞吐均值 **293.8082 tok/s，样本 CV 0.8438%**，相对原六轮 **277.3692 tok/s，CV 0.4952%** 增加 **5.9267%**。这是运行状态变化，尚不是某个优化的因果收益。

本报告只读取既有结果、日志和安装源码，并执行 CPU 离线分析。没有 GPU 查询/计算、HTTP 请求、torch/vLLM 导入、JIT 或服务修改。原始矩阵、trace、配置和共享手册保持不变。

## 显存变化时间线

以下时间均为 UTC。GPU 数字来自既有监控文件，每一行四卡一致；不是本轮重新查询。

| 时间 | 证据 |
|---|---|
| 16:34:12–16:36:16 | guard0012 三轮，显存每卡 95,583 MiB；窗口均值 276.2263 tok/s，CV 1.5384% |
| 17:04:23 | matrix batch15 开始 |
| 17:04:27.271 | batch15 首个 case 的 GPU 采样为 95,583 MiB |
| 17:04:35.249 | 四卡增至 96,639 MiB |
| 17:04:36.269–.278 | 四 rank 底层分配器申请 578,813,952 bytes（552 MiB）失败；日志称可用仅 62,455,808 bytes（59.56 MiB） |
| 17:04:37.247 | 四卡降至 91,115 MiB，比峰值减少 5,524 MiB |
| 17:04:45 | 服务仍有 384 个 running 请求，日志输出吞吐 4,187.9 tok/s |
| 17:17:39–17:22 | 后续 case 监控已稳定为 91,311 MiB |
| 17:36:47–17:37:01 | Compressor A 独立微基准实际运行 |
| 17:40–17:42 | NCCL ABBA 独立微基准运行 |
| 17:47:20–17:49:18 | post-screening 首组三轮，窗口均值 292.2561 tok/s，CV 1.6520%，显存 91,311 MiB |

释放发生在 batch15 的首个 case `2caf8391432b318d8a20f6d7`：cold code、256 输入 token、512 输出 token、C384，504 个请求全部成功，零超时。它不是 batch15 后段 cold math、8192 输入 token、C256 出现 120 个超时时才发生的释放。

因此，**17:36 之后的 A/NCCL 独立筛选不可能触发这次 17:04 的显存下降**。但 16:36 至 17:47 之间没有同输入单流锚点，尚不能确定速度漂移具体发生在哪一时刻，更不能仅凭先后顺序把速度变化归因于分配器回收。

原始证据：

- `outputs/vllm-serve.log:35256–35259`，使用 LF 行号；文件内进度条含 CR，Python universal-newline 行号可能不同。
- `outputs/bench/sota-baseline-20261103/matrix/cases/2caf8391432b318d8a20f6d7/formal-001-ae3b1c4b97794e8ba57c7b1ff5c84f61.json.gz` 的 `gpu.samples`、`summary`。
- `outputs/bench/sota-baseline-20261103/control/state.json` 的 batch15 起止时间。
- `outputs/reports/035-candidate-screening/compressor-pilot-20261103/execution.json` 与 `nccl-abba-20261103/*/plan.json`。

## 单流可比性和步时线索

下表全部为原始 169 输入 token /512 输出 token、C1、相同请求参数和输入引用 hash；吞吐统一为轮均值，不与 `summary.csv` 的轮中位数混用。

| 组别 | 轮数 | 窗口均值 tok/s | 样本 CV | 输出 token / draft step | 客户端 decode 总时长 / draft step |
|---|---:|---:|---:|---:|---:|
| anchor | 6 | 277.3692 | 0.4952% | 3.25217 | 11.39700 ms |
| guard0012 | 3 | 276.2263 | 1.5384% | 3.24187 | 11.40753 ms |
| post-screening-a | 3 | 292.2561 | 1.6520% | 3.26219 | 10.83668 ms |
| post-screening-six-round-a | 6 | 293.8082 | 0.8438% | 3.27628 | 10.82436 ms |

前三组每轮服务器计数增量均为 20 个成功请求、10,240 个输出 token，prefix hits 增量为 0；请求观察并发为 1。guard0012 到首组三轮 post 的 output/draft 只增加约 0.626%，客户端 decode 时间/draft 减少约 5.004%。SSE 间隔中位数由约 11.39 ms 降至 10.81–10.89 ms，变化主要表现为每步节奏缩短。它包含客户端发送/接收、调度及 profiler 以外的时序因素，不是 GPU kernel 时长。

原始 anchor 与后续组的 `matrix_run.py` 文件 hash 不同；guard0012 与 post 的四个测量文件 hash 一致，形成更强的同期控制。三组语料 SHA256 均为 `89b1acd023a6ea9cdebc636d94aea440f27f3b188361ea19866129429f56448e`；请求的 messages_ref hash 均为 `c97d7f573c8a4be1f46d22abd7e8dd99b08c401f650c07ed2cd53d8c569d5f05`。temperature=0 仍不能保证本次投机路径逐字确定，观察到同组请求输出 hash 不同，接受率比较应保持统计口径。

六轮新状态额外核对为120个成功请求，全部169输入/512输出，prefix hits增量0，显存每卡91,311 MiB，加权接受率45.6194%。汇总证据：`outputs/bench/sota-baseline-20261103/control/post-screening-20261103-six-round-a/drift-review.json`。旧原始记录及首组三轮分别在 `anchor/`、`control/guard-0012/`、`control/post-screening-20261103-a/`。

## 源码支持什么

安装目录：`/home/zoujiarui/aiinfra/.venv/lib/python3.12/site-packages/`。

| 路径 | 支持范围 |
|---|---|
| `torch/cuda/memory.py:276` | `num_alloc_retries` 表示失败 cudaMalloc 后清缓存并重试；`num_ooms` 表示最终抛出 OOM。警告、显存骤降、服务继续运行符合可恢复分配失败机制。当前安装包没有该警告对应的 allocator C++ 实现，不能声称已验证具体重试分支。 |
| `vllm/v1/worker/gpu/cudagraph_utils.py:518` | MRV2 常规 dispatch/replay 查找已有图，没有观察到按内存压力逐出图。`release_graphs()` 的检索调用位于 Elastic EP 扩缩容，与当前配置不符。 |
| `vllm/v1/worker/workspace.py:242` | workspace 在捕获后锁定，没有观察到低负载自动缩容路径。 |
| `vllm/v1/core/block_pool.py:827` | prefix reset 清理哈希/块管理状态，不等于释放初始化时分配的 KV tensor。 |
| `vllm/compilation/breakable_cudagraph.py:363` | 首次捕获可能 GC/empty_cache，但没有本次新捕获的实物证据；优先级低于已观测分配失败。 |
| `vllm/utils/jit_monitor.py:136` | 使用 `warning_once`；没有晚间新 JIT 警告不能证明没有新 shape 编译。 |

当前证据支持“压力触发回收闲置缓存显存”的解释，不能说明 5,524 MiB 全部属于哪一类缓存，也不能推导活跃权重/KV/graph 张量被重排、迁移或压缩。缓存释放自身不会自动更换已捕获图的 kernel。

## 因果证据缺口

1. 没有释放前后的 worker allocator allocated/reserved/inactive-split、num_alloc_retries/num_ooms 增量；NVML 总显存不能替代这些类别。
2. 没有紧贴释放事件前后的同输入单流控制，因此显存释放和性能漂移只能分别定位，尚不能建立因果。
3. 现有监控采集 SM 时钟、功率、温度和 throttle 状态，未完整记录显存时钟、所有硬件运行状态及跨 rank 等待；相似平均 SM 时钟不能排除全部硬件因素。
4. 一次短 trace 仅含相邻步，不是独立重复。旧 trace 首两步含明显跨 rank 到达等待；新旧对比必须同时保留全窗和同样的后六步敏感性视图。
5. 图的 kernel 名、grid/block、node ID 相同，仍不等于输入/中间数据、指针、依赖边、资源竞争和执行时序完全相同。不能仅凭签名一致否定所有运行状态变化。

保留当前状态比主动 empty_cache 或重启更有诊断价值。若已有 worker 内只读观测接口，可记录分配器累计状态与图数量；单次累计值也无法重建历史增量。不为补证据向正在运行的服务注入新 hook。

## 新旧 trace 的离线对比

两次 capture：`034-current-sota-trace/20261103T155230Z` 与 `034-current-sota-trace/20261103T180534Z`，输入均169 token、输出均64 token，capture 脚本及语料 hash 相同，profile 配置均 delay=2、max_iterations=8。两次完整请求的接受数量不同，不能把请求总时长作速度 A/B。

已复用现有 stdlib analyzer，输出到新 trace 的 `offline-rank0-v2/`。两次 rank0 均实际观察到 **8 个 generation 标注、8 个 target scope、8 个 draft scope、16 次 graph launch**；不能用完整请求 draft 总数（旧12、新18）替代 trace 窗口分母。

跨 trace 的 node/kernel 签名、调用次数和分项时序核对已写入本目录 `trace-comparison.json` 与 `trace-comparison.md`，完整命令保存在 `compare_traces.py` 的帮助信息和比较报告。所有 trace 读取按顺序在一个低优先级 CPU 进程执行。新旧rank0计数、逐步span与分类耗时和另与原有analyzer结果逐项交叉校验通过；读取前后源trace大小与mtime保持一致，JSON保留SHA256。

四rank各自的新旧trace均为16,942个kernel，target图每步1,912节点、draft图每步153节点。所有graph ID、node ID、kernel名称/grid/block/寄存器数/shared-memory签名及stream映射完全相同，零节点签名变化。每份trace内部8次replay的这些签名也一致。唯一eager签名计数差异是`_zero_kv_blocks_kernel`：grid `[2,120,10]`旧2次新3次，`[3,120,10]`旧2次新1次，总调用数不变。

去除cache_salt后的payload完全相同，但输出在共同前缀`We need to write a complete`（27字符，不是token）后分歧。完整请求旧接受率90.00%、新53.33%。trace没有token ID、路由记录或张量内容，因此不能恢复同token、同expert的执行轨迹。图签名一致只支持“本次窗口没有明显换用另一组kernel/形状”，不能证明动态参数、路由或数据相同。

四rank后六步span均约11.836→11.094 ms；相邻步CV旧约1.18–1.20%、新0.96–0.98%，均不是独立请求重复CV。rank0同时有：

| 观测量 | 旧 ms/步 | 新 ms/步 |
|---|---:|---:|
| kernel耗时和 | 14.5610 | 14.3458 |
| kernel时间区间并集 | 11.1128 | 10.6741 |
| 整步GPU span | 11.8359 | 11.0942 |
| span减去kernel并集 | 0.7231 | 0.4201 |
| kernel和减去并集（重复计算的重叠） | 3.4482 | 3.6717 |

所以观测差异同时包含单kernel耗时、重叠和未被kernel覆盖的间隙变化，并非单个类别减少0.74 ms。首步profile扰动也不同：旧rank0首个AllReduce53.3035 ms，新rank0仅14.528 µs，但新rank1–3仍约1.9–2.46 ms。旧rank0含212,577个Python事件，新仅30,324个；这些差异进一步限制全窗比较，不能把profile请求墙钟下降当无profile吞吐收益。没有逐步跨rank时钟校准及依赖图，不将差值解释为严格通信或调度因果分解。
