# Task4 工作量感知路由候选（2026-11-19）

状态：代码已落盘，未激活。当前基线服务、sitecustomize、旧 affinity 模块、启动配置、权重和共享 task3 环境均未修改。正式三项吞吐收益尚未测量。

## 为什么改

已有 AgentX C64 晚期同一 16 步 trace：DP1 prefill 112357 tokens、GPU compute union 11.35 s；DP2 prefill 2128 tokens、compute 2.48 s、未被计算覆盖的 collective 11.86 s。当前只按请求数量、KV 压力和固定亲和 credit 的路由无法区分 200K 未处理历史与已经进入 decode 的请求。这个证据支持减少新请求落点的工作量失衡；不证明所有通信等待都能消除。

## 实现

- `runtime/patches/task4_workload_router/routing.py`：独立 opt-in 路由，保留上游 inflight bookkeeping。候选 rank 分数是现有剩余 prefill token、未进入快照的 frontend pending、decode/request slot 和 KV 压力，再加本请求预计未缓存 token。slot token 单位来自当前 token budget / max seq，属于待实测的策略先验，不宣称真实毫秒。
- `telemetry.py`：scheduler 每 rank 50 ms 上限发布一次小型 CPU JSON 快照，原子 rename、同机 monotonic 时钟、launch generation 隔离；没有全 rank barrier。请求 ID 只存 BLAKE2b 摘要，不存 prompt/token/salt/密钥。
- `scheduler_logic.py` + `scheduler.py`：AsyncScheduler 子类，super 调度算法保持不变。prefill 完成量依据 computed 减去当前代 inflight，而不是已排队量；保存每份 SchedulerOutput 的真实 prefill 在途工作，处理 abort 后仍在 GPU 的 orphan 工作。
- 当前代剩余量不减掉已抢占旧代的 stale inflight；旧代仍在途的 prefill 单独附加。复杂抢占与 decode 同时残留时是保守上界估计，不会把旧输出当新代执行进展。
- 账本按 request ID 去重，重复路由不重复收费，finish-only 消息回收。发出 abort 不立即释放，等权威 finished acknowledgement；scheduler orphan 继续计入尚未返回的 GPU batch。
- 只有首次实际产生 token 后才登记完整 prompt 前缀提示。历史 dispatch 本身不认为缓存完成；prefill_stats 的 local cached tokens 校准预测，CPU/外部恢复不当作免费 GPU 命中。
- namespace 复用已验证的 cache_salt 指纹；LoRA/MM/embedding/pooling、streaming input 保留上游行为。
- 快照缺失、损坏、活跃工作超过 2 s 未刷新即回退原 affinity 策略；不把未知负载当零。空闲 rank 不产生心跳，单 frontend 下允许使用同一 generation 且 publisher PID 存活的空快照，新突发由 frontend pending 保持下界。
- 首版限定单 API frontend（当前配置为 1）；多 frontend 自动回退，不宣称跨 frontend pending 精确协调。

## 证据

`tests/test_workload_router.py`：21 项 CPU 测试通过，涵盖：
异步两个 8K batch 的完成计数、抢占旧代隔离、abort orphan、pending/snapshot 不重复、相同请求数但 prefill 不均、缓存收益与队列代价权衡、salt 隔离、dispatch 未完成不宣布缓存、local miss/外部命中折扣、tokenless error、generation/半写/过期回退、显式 rank、重复 request ID、finished-only 回收、静态输出回调约定、streaming/adapter 回退和上游 hook 返回值。

测试记录：`results/workload-router-cpu/tests.log`；源码指纹与状态：同目录 `evidence.json`。
六份上游文件 SHA256 固定在 `source-pins.json`，正式 install 与 scheduler 构造时核对。实际 vLLM 的 WorkloadAsyncScheduler 导入成功，CPU-only；没有 GPU 作业。

## 后续由主线程激活

只在完整基线测完、review 后新建候选 config。应基于既有 candidate001 的统一三项服务配置：

1. `TASK4_PREFIX_AFFINITY=0`，不要叠两层路由。
2. `TASK4_WORKLOAD_ROUTER=1`。
3. 每次 launch 生成唯一 `TASK4_WORKLOAD_GENERATION` 和 task4/results/新轮次下的 `TASK4_WORKLOAD_SNAPSHOT_DIR`。
4. 在 task4 sitecustomize 用该 flag 调用 `task4_workload_router.install()`；目前没有安装 hook，模块 import 不改类。
5. scheduler cls 改成 `task4_workload_router.scheduler.WorkloadAsyncScheduler`；其余推理参数保持所选 candidate001 一致。
6. 活动确认必须看到 workload_routes 增加和四份当前代快照，并用当前服务 /metrics 核对正常请求完成；只有配置 flag 不证明生效。
7. 完整三项同口径测量，不在正式计分窗口采 profiler；之后比较 trace 各卡 prefill token 分布和 exposed collective。

## 限制

这是新请求 placement，不是请求迁移、cache residency 证明、通信协议改变或算子优化。尚无 GPU smoke、长上下文功能验证、数值等价或性能收益证据。token 工作量是代理，长上下文 attention、KV 恢复成本和专家通信代价仍需实测；如果收益不成立，应卸掉此候选，不污染基线。

## 独立 review 后修订

修复真实 EngineCore 对 schedule(throttle_prefills) 调用的参数转发；补缺失/字符串/NaN 快照字段回退测试。缓存可信度用未折扣的原始匹配深度作分母，避免只命中一半时反复上调；连续部分命中测试收敛。21项 CPU 测试通过，仍未激活。


## Abort orphan 去重补丁（05:11 UTC）

快照升级 schema 2，新增 orphan_requests（request_key -> 实际在途 prefill token）。orphan_prefill 保留为可核对汇总，reader 验证汇总与逐项一致，active 与 orphan map 不重叠。

router 将 pending 的 request_key 同时与 active/orphan map 去重。请求已 abort 而 finished acknowledgement 尚未到达时，不会把原100K pending与仅剩8K GPU工作叠加；finished ack清掉pending以后，这8K仍保留，直到GPU output返回才消除。独立时序测试覆盖 dispatch -> GPU在途 -> abort -> finished ack -> GPU completion；另有旧schema/缺map/错误汇总/负值/双map重叠的回退测试。21项 CPU 测试通过，仍未激活。
