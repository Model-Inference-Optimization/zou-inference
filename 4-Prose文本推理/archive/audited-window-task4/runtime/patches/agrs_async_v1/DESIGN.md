# task3 AgRs async prototype v1

状态更新：主代理已执行真实四卡微基准：eager 30 组及 native DBO 两微批三层链四 rank
通过；graph 两组（含 zero-token rank）各 10 次重放四 rank 通过。结果位于
`task3/results/agrs-micro-{eager,graph}-20261112-a`。这些证明接口数值与图 canary，尚不能
证明模型精度或正式 workload 收益。补丁作者未编辑共享 vLLM、sitecustomize 或启动器；
实际服务开关由主代理集成和控制。

## 已定位的阻塞

当前 vLLM 0.32.0 的 `AgRsAll2AllManager` 位于
`vllm/distributed/device_communicators/all2all.py:67`。
`dispatch` 在 :129 将 hidden states、top-k weights、top-k ids 和可选 scales/LoRA
mapping 交给 `all_gatherv`；`combine_into_output` 在 :209 走 `reduce_scatterv_into_output`。
这两者调用 PyNccl 时默认使用 **当前 CUDA stream**，其 host launch 本身并不等待 GPU。
问题是 prepare/finalize 当前沿计算流排队，没有为另一 microbatch 暴露异步调度窗口。

`prepare_finalize/naive_dp_ep.py:72` 的
`MoEPrepareAndFinalizeNaiveDPEPModular` 未覆写 `supports_async`，继承返回 False。
因此 `modular_kernel.py:1188` 的 `_prepare` 和 :1379 的 `_finalize` 在 DBO 下会断言。
只让 supports_async 返回 True 会进入未实现的 abstract async 方法，并不能修复。

## 原型实现

`agrs_async_v1.py` 只给该 **modular class** 增加三个方法：

1. `supports_async() -> True`。
2. `prepare_async(...) -> (hook, receiver)`。
3. `finalize_async(...) -> (hook, receiver)`。

保留原 `prepare` / `finalize` 方法对象，以它们为 delegate，避免复制并逐渐偏离现有
量化、静态/动态 scales、NVFP4 swizzle、LoRA extras、top-k 权重、NoOP/Delegate reducer、
对称内存和非均匀 token sizes 逻辑。整个 delegate 在通信流上 enqueue，因此量化与
本地 top-k reduction 也随之移动；这部分是否应留在计算流，是后续单变量优化。

每次操作有独立 receipt，其依赖为：

```text
caller compute:  producer kernels -> record ready -------- independent compute -> wait done -> consumer
                                             \                                 /
comm stream:                                  wait ready -> original delegate -> record done
```

DBO 下使用公开的 `dbo_switch_to_comm()` / `dbo_switch_to_compute()` 取得并恢复
native DBO streams；原型内部不 yield，也不修改微批上下文私有字段。非 DBO 下使用
每个 CUDA device 一个惰性初始化的后台流，避免每层创建流。

`modular_kernel._prepare` 已经执行以下调度，不需要对它打补丁：

```python
dbo_maybe_run_recv_hook()
hook, receiver = prepare_finalize.prepare_async(...)
dbo_register_recv_hook(hook)  # 存到下一 microbatch 上
dbo_yield()
a1q, scales, meta, ids, weights = receiver()
```

`_finalize` 类似：先发 finalize_async，随后调 shared experts，再注册 hook/yield/receiver。
DBO 两个 microbatch 当前共享 compute stream；hook 特意捕获**结果消费者的原计算流**，
避免假设 hook 恰好在原 microbatch 中执行。hook 只 enqueue `wait_event`，不调用任何
CPU/GPU synchronize；receiver 再幂等调用 hook，因此直接使用 receiver 也正确。

输入 tensor 在通信流上 `record_stream`，返回 tensor 在原计算流上 `record_stream`；
receipt 额外保留 inputs 与 events，避免跨流异步消费时提前回收。每个 receipt 都有独立
events，因此 ubatch0/ubatch1 不会复用单个 event 槽而串扰。原 delegate 的异常仍然上抛，
finally 恢复计算流。

## 安装边界

模块 import 完全惰性：不导入 torch/vLLM，不初始化 GPU，不主动安装。以后由主代理在
**task3 自己的 worker 启动流程、模型构建之前**显式加载并调用：

```python
# 示意；本原型没有把此代码加入任何启动路径。
import importlib.util
import sys

path = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/agrs_async_v1.py"
spec = importlib.util.spec_from_file_location("task3_agrs_async_v1", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.install()  # 默认 eager-only；所有相关 worker 都必须安装
```

安装检查 naive_dp_ep.py 与 ubatching.py 的精确 SHA256，运行时检查 manager 是 AgRs。
重复同选项安装幂等，变更选项须新 worker，避免热切换。
monolithic path、passthrough/b12x 自管 dispatch、其他 All2All manager 都不受支持。
本补丁不会绕开 V2 runner、DBO+spec、LoRA、PCP/DCP 等配置门禁；现有的另一项
`TASK3_ALLOW_UNSUPPORTED_DBO_SPEC` gate overlay 与本补丁是两个不同的研发机制。

## 已完成的 CPU 验证

`verify_cpu_contract.py` 只使用 Python 标准库及 fake streams/events，验证 import 惰性、
producer -> comm -> completion 的依赖边、hook/receiver 幂等、native DBO 流恢复、
异常传播、两微批隔离、张量引用保留、delegate 的精确参数和返回 identity。
它没有导入 torch/vLLM，也不应被描述为 NCCL 或模型正确性验证。

执行：

```bash
python3 /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/verify_cpu_contract.py
```

## 还没有验证、必须逐层修复的问题

1. **CUDA/NCCL 数值与实际 overlap。** fake-event 测试不能证明 CUDA allocator、NCCL
   communicator ordering 和事件依赖实际无误。已有同 communicator 的跨流通信可能在
   NCCL 内部串行化。若 trace 显示串行，先识别是 producer dependency、SM 竞争还是
   communicator serialization；只有最后一种才评估独立 sibling communicator，并且
   所有 rank 同顺序初始化。不能据首次失败淘汰 AgRs overlap。
2. **CUDA Graph。** 默认在 capture 时抛明确错误，先做 eager canary。允许图的专用
   worker 可 `install(allow_cuda_graph=True)`，非 DBO 必须 eager 预热后台流。
   新 events 在 capture/replay 中的 fork/join、record_stream、图私有内存池与 high-water
   symmetric buffers 需实测；若失败，按 `(ubatch, phase, capture shape)` 固定 event/buffer
   生命周期。不能把未通过的图路径静默当作支持。
3. **Torch compile / custom op。** 当前原型添加 Python callback 和 stream 操作，需查看
   编译是否 graph-break 或被重复 trace；优先 eager 解耦，再用精确 trace 定位 opaque op
   边界。只绕 DBO 配置 gate 无法解决此路径。
4. **Shared experts 调度改变。** supports_async=True 会让 runner 选择
   MK_INTERNAL_OVERLAPPED，从而把 shared expert 计算安排到 finalize_async 之后。
   原型提供 combine/shared-expert overlap；和既有 aux-stream 方案的收益需 trace 与
   A/B 评估。若回退，修调度或缩窄 async 生效范围，保留失败证据。
5. **DBO + speculative。** 该原型只解决 AgRs modular 通信接口缺口。batch slicing、draft
   proposer、accept/reject、padded tokens、KV slot mapping 属于另一个验证面，不能由本
   补丁宣称正确。父任务的 DBO+spec canary若再失败，应继续修实际新栈。
6. **LoRA 与对称内存。** 委托保留它们原始语义；DBO+LoRA 原来仍被门禁拒绝。
   已有 symmetric scratch 的 key 含 ubatch id，但每层/相位跨流复用仍需 memcheck。
7. **空/非均匀 rank sizes、最后尾批。** 先测 [32,32,32,32]，再测 [0,1,3,7] 等形状。
   完整 workload 的最后 drain 更不能假定始终四 rank 同形状。

## GPU 验收顺序（由主代理独占安排）

原型作者未启停服务、未运行 GPU。主代理先核验 GPU 4–7 与端口独占，所有输出保存在
task3 新目录；不触碰 GPU 0–3，不覆盖失败日志。

1. **四卡微基准，eager、无 spec。** 相同随机 seed 的 synchronous delegate vs async
   prepare/finalize，逐张量比较 gathered activations/scales/ids/weights 与最终 output；
   检查静态 scales、动态 scales、deferred quant、topk=1 router input weight、
   Delegate/NoOP reducers、非均匀/零 token rank，至少循环数百次并反复复用内存。
   每例在同步实现自身允许的 dtype/量化范围内，整数严格相等、浮点用预先固定容差。
2. **DBO 两微批合成链。** 让另一个 microbatch 有足够独立 GEMM；CUDA trace 必须显示
   Ag/Rs 在 comm stream 与另一 ubatch compute 区间交叠，且没有 device synchronize。
   检查 callback 顺序与最后一个 ubatch 的 hook flush。数值再与未拆批同模型对齐。
3. **模型短 canary。** 先固定 eager + no spec，仅切 async mechanism，256/256 成功
   不是此短检查的要求，但输出/token/KV error 必须零。再分别加入 DBO、图、spec，
   每次只改变一个机制，并保存每次失败的完整新栈。
4. **完整 A/B。** 只比较符合 workload-contract 的 task3 owned anchor，固定同一语料
   哈希、token accounting、KV lifecycle、256 planned/sent/completed/successful。
   统计完整 formal wall 含 TTFT/新输入/尾批，报告 aggregate output tok/s、TTFT、decode
   分布、CV、缓存证据与 GPU 资源。新 trace 量化 comm/compute overlap，不能只看总和。

通过以上门禁后，才把此路径的成绩写入 task3 scoreboard。未通过时保留为需修复的
研发分支，不把外部成绩或 sibling-task 数据当作本次实测。
