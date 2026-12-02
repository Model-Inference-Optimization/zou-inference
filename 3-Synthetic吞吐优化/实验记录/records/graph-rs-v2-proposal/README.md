# Humming Graph RS V2：流池复用修订

V2 针对expanded gate002的changedcapture失败，旧proposal/失败结果保留。PyTorch默认优先级stream池为32条round-robin，new Stream对象可能是已有comm的相同CUDAhandle。每slot现在锁前预留2条不同底层handle，wholecapture选择不同于真实compute的一条；仍保留distinct校验，capture不分配stream。新增actualCUDA/vLLMTLS一致性核对，发现不一致直接拒绝并输出stage/handle，不全局改streamcache。metadata保留caller/commhandle。详细源证据 `/tmp/humming-graph-rs-stream-fix-review.md`。

22组CPU协议检查通过；新增32poolwrap复现、两个alias方向、TLSmismatch和nativeDBOsamehandle拒绝。旧18组保持。`graph_rs003.py`保持gate002全部数值/changedcapture矩阵，要求V2resourcekey。尚未GPU运行，不能用旧384点已过代替本次changedcapture资格。

此目录仅是本地、未运行的增量提案。没有启动服务、运行 GPU/bench、安装依赖或写服务器。现有正式最好成绩仍为 2361.225 tok/s；本包没有正式成绩，不能据此预测 5000 tok/s。

## 最小变化

入口 `c64_humming_graph_rs.extension.HummingGraphRSServiceExtension`。父类仍是当前 V2 的 `HummingSinglePacketServiceExtension`，先执行父类初始化，随后在 model/PF 尚未构造时替换 V2 模块自己的 `_CLASS`，不再包装原生 factory、不替换活对象。要求独立 optin `SYN_HUMMING_GRAPH_RS=1`，父 V2 的 optin、参数及源校验继续生效。没有自动 launcher。

候选 PF 只覆写 `finalize_async` 和初始化/元数据，不覆写 prepare、prepare_async、同步 finalize 或 Humming 计算。eager 保持父方法；capture 只接纳准确 BF16/H4096/TopKWeightAndReduceNoOP、top6、原容量与布局。已识别的 capture 不支持的数学/布局回父同步方法；不一致的 DBO 线程或 stream bookkeeping 在访问 workspace/callback 前拒绝，不能泛称父 fallback 安全。

whole-decode 路径用预建 side comm stream；native DBO 路径验证当前线程/上下文/compute stream 后，使用原生 plain switch_to_comm/compute。两种路径均创建本次 capture-local ready/done：compute ready → comm wait → 原 native BF16 combine_into_output → comm done → 返回 compute 执行原共享专家 MLP → own receiver join。peer hook 不等待本 RS。原 callback 的尾 peer 规则保留。

## 资源与生命周期

首个 post_init_setup、锁和捕获之前遍历 pinned WorkspaceManager 的真实 slot dictionaries，预留每 `(ubatch,lane)` 一个 GraphSlot/两条不同底层handle的side stream，并复用父图缓冲 key：

```python
("task3_agrs_nightly_combine", "graph", 4096, torch.bfloat16, 34304)
```

原类型 `c64_humming.agrs.CombineStorage`、原容量 268 MiB/slot、跨 43 层共享；不按层复制，不再另建全尺寸 combine buffer。重复 post_init 验证既有资源；锁后缺失拒绝。`_alloc_context` 用于 tensor 预留。内存余量必须由 root 在服务前核验。

capture 图缓冲 `last_done` 永远不写 eager event。每个 receipt 的新 ready/done 仅属于本 capture；slot.pending 防同 slot 在 own receive 前复用，重复 receive 拒绝。异常 enqueue 保留 pending 以拒绝未资格复用。NoOP partial 必须来自父 combine tensor 的同一 untyped storage、offset0、连续 H4096 stride；使用 storage pointer 而非空 tensor data_ptr，避免 zero local rank 的错误判定。通过该检查后把同一 `fused_expert_output` 对象交给 NoOP 的 `output`，保留原同步路径的对象 identity，避免同存储不同 view 触发无意义 copy_。输入/output 生命周期按原 record_tree 交接 comm/compute。

旧 B12X `agrs_graph_overlap_research` / `packet_graph_overlap_research` 仅为源证据参考，本包不导入或调用其 installer。父状态字段明确改为 `native_finalize_unchanged=False` 并标记本 graph adapter；实际 metadata 还要求新 PF class、43 target layers 及量化对象 identity。draft 实例单列，不当作 target 层数。Python counters 包含 setup/capture，不能当作 graph replay 次数。

## CPU 资格

运行 `python3 -B verify_cpu.py`。目前 22 组协议测试通过，实际候选类采用注入 fixture，未导入 torch/vLLM/Triton：

- eager 原样与 prepare 继承；whole-decode fork/shared-before-own-join；native DBO switch/restore/tail；unknown DBO fail-closed。
- 全 2 ubatch × 2 lane 独立图资源，43 次 post-init 不增长；锁后 missing、capture 分配、resource schema 和 eager event 污染拒绝。
- capture-local 新事件、pending 与 duplicate receive、错误 stream、RS 异常恢复、两 slot 同时待接收、43 层循环及 graph/eager/changed-capture-stream 切换。
- zero-local/uneven/mixed4175/80 和 ID32 的控制流保持原 native collective 输入/output；准确 NoOP owner alias；安装范围静态核验，以及实际 install 函数的注入测试（旧实例拒绝、准确类替换、继承 prepare、状态字段与重复安装拒绝）。

这仅证明 Python 协议；不证明真实 CUDA capture、四 rank collective 顺序、数值、完整模型正确性或提升。

## Root 决策前的真实资格

先资格，再启服务或统计成绩。所有 GPU 调度仅由 root 串行执行，物理卡仅 0–3，绝不触及 4–7。

1. 当前 actual layer0 E64 原权重、原 native Humming prepare/FP4 experts/BF16 RS，加上真实 native shared MLP；若只能做 sharedGEMM，必须按替代性质单独标记。准确配对 sync/async full chain，改变输入/routes、毒化 full buffers、byte packet、独立同精度 expert oracle、独立 BF16 RS FP64-sum reference、共享 MLP 原权重参考。不能只验证两臂彼此相似或接受率。
2. whole-decode graph 与真实 native DBO 分开资格：双 lane、zero/uneven/mixed/all-prefill、ID32/64、changed captures、eager↔graph、43 层连续 pool 复用；检查 finite/invalidzero/收集顺序，无额外 rank 等待。ABBA、以最慢 rank 的完整 full-chain 区间报告。CPU 模拟中的 shape 是控制流覆盖，不能冒充此处数值资格。
3. 真实完整模型 74 canary，实际43层/新 PF/原 quant identity 与 replay trace；证明 RS/shared MLP 真重叠且没有更长 critical path。原失败/异常/日志与原始结果完整保留。
4. 原 bench 服务 synthetic-v1/C64 正式 120 秒，实际输入4100/output1024/cache0，runner/profile 不变，至少重复正式测量核验吞吐与正确性。microgate 结果不能报正式分数。当前 target graph 的 exposed comm8.84ms 不能全部视为可隐藏；shared MLP 本身仅约1.2–1.5ms，资源争用仍未知。

## 文件

`dependency-pins.json` 固定实际 native、父 Humming/prequant/V2 singlepacket；`source-pins.json` 固定新包 Python；`manifest.json` 固定交付目录；`cpu-evidence.json` 是本机协议测试原输出。父文件、共享 venv 和原始权重完全未修改。

源复核：[API review](/tmp/humming-graph-rs-api-review.md)。设计证据：`/tmp/humming_graph_rs_proposal.md`、`/tmp/humming-structural-profile-findings.md`、`/tmp/shared-overlap-history.md`。
