# Graph RS 四 rank 门控候选

仅本地准备、尚未执行 GPU。ROOT 是 `/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127`；本包没有服务 launcher、安装器或 GPU 自动执行。仅 root 串行调度物理 GPU0–3；4–7完全不涉及。所有实际失败、stdout、每rank jsonl/summary都应保留。

## 最低证据范围

`graph_rs001.py` 对比两臂，使用同一真实层0每rank64专家、官方FP4原权重、原Humming Group32动态MXFP8/clamp10、同一实际V2 prepare/shape-policy/native DP counts和原BF16RS：

- sync：V2 PF `prepare_async` → Humming专家 → 父同步capture finalizer → sharedGEMM → own receiver。
- async：同一V2 prepare → Humming专家 → **新graphRS类真实 `finalize_async`** → sharedGEMM → own receiver。

不是手写eventdemo，不重新实现prepare。类由实际 `packet_pf.build_class(D)` 与 `graph_rs.build_class(D,BaselinePF)` 构造；调用新包真实finalizer，捕获后断言每个async实例 `capture_whole`真实走过且没有capturefallback。元数据保留实际class、counts/selectedpath和finalizer counters，Pythoncounter不当作graphreplay次数。

sharedGEMM使用真实 `layers.0.ffn.shared_experts.{w1,w3,w2}.{weight,scale}` FP8原权重，独立展开128×128 E8M0块scale后BF16GEMM、clamp10/SILU、BF16downGEMM。这是 **BF16 sharedGEMM替代负载**，不是原生动态FP8激活/DeepGEMM共享MLP。报告始终 `native_shared_MLP_qualified=False`。它只能给capturefinalizer/RS/资源寿命的最低真实GPU证据，不能用其性能外推原生共享MLP或完整模型。

native DBO线程没有伪造；只资格真实 `torch.cuda.CUDAGraph` whole-decode，两条独立workspace lane依次执行。`native_DBO_threads_qualified=False`；不宣称双lane并发、DBO或43层完整模型已资格。

## 覆盖与独立参考

默认4组counts：80/80/80/80（packet），0/40/80/120（V2 zero-rank父FP8multi回退），1/40/80/120（uneven且最小rank1），4175/80/80/80（已资格mixedpacket）。ID32/64，global/owner0/skew/clamp/zero/invalid routes，两个changed generations、2独立lane。

源自pinned singlepacket002的独立CPU FP4展开/原精度MXFP8 recipe与独立q/scaleword字节参考保持。两臂的全部AG字段逐byte核验、输入immutable、有限值、所有nolocal/invalid行准确zero、fullbuffer poison；采样行明确来自每rank `min(oracle_rows,localrows)`，不会越界或重复冒充zero-rank数据。RS采样参考为四rank实际BF16partial的CPU FP64求和再BF16，另有独立expert recipe complete reference。sharedGEMM单独CPU原权重BF16中间舍入参考；路由+shared相加也核验。

graph与eager使用真实各自owner，eager调用后恢复保存的capture owner引用，避免检查旧eager输出冒充graph。后续在不同capture stream重新捕获，相同slot图资源、graph→eager→newgraph，再改变input/routes执行。每组还3层连续graph replay，以非线性残差更新输入，验证同slot跨层复用；这不是全43层模型。可把 `--reuse-layers`在2–43范围内调整；不改变正式runner合同。

计时为ABBA、每次取4rank最长full-chain时间，两独立lane依序、包含真实V2 quant/AG/pack/unpack/Humming/BF16RS及替代sharedGEMM/相加；不输出tok/s，更不当作正式120秒窗口分数。没有独立trace前，计时变化也不直接证明原生sharedMLP重叠。

## Root执行前

先人工review源码/pins与 `/tmp/humming-graph-rs-proposal/`。脚本只在显式 `--run-gpu`、CUDA_VISIBLE_DEVICES恰为0,1,2,3、WORLD_SIZE/LOCAL_WORLD_SIZE恰4才导入GPU依赖。拒绝已有TASK3_环境、PYTHONPATH、TRITON_INTERPRET和未知缓存位置；缓存只能在ROOT/runtime/cache，结果只能在ROOT/results。不要从用户服务进程继承激进环境变量。

新graphRS包与当前V2singlepacket包必须按各自manifest部署于ROOT/runtime/patches。脚本通过完整dependency/source校验后调用 reviewed `c64_humming.agrs.install()`，仅修改此门控进程内的PF class；不写共享venv、不启服务。共同recipe文件和native源都预先校验SHA。

root应在外层提供总时限与整个torchrun进程组的失败清理，不能依赖collective异常自动终止其他rank。脚本的Gloo协调失败用于保留可达rank错误，NCCL/capture hang仍须外层timeout。不要停止或查询/接管任何4–7进程。首次最低验证可以只选 `--shapes '80,80,80,80' --routes 'global,zero,invalid'`，但输出只覆盖该子集，不能标全形状资格；完整默认集才覆盖本README所列默认矩阵。

## 本机CPU核对

`python3 -B graph_rs001.py --cpu-check`仅解析AST和shape/采样/packet布局，未导入torch、未GPU执行。`verify_source_cpu.py`还检查实际PF构造/调用、新捕获路径断言、graph/eagerowner恢复、zero采样去重、精度标记和生成结果与pinned来源一致。

`singlepacket002-reference.py.txt`为只读源快照，`build_gate.py`严格唯一字符串锚生成脚本，不能按行号猜。源SHA为250b937736bfbc708d7eb665ed6f53549f7fbfb0ad654c2640e8f983a8b7634e。本包CPU通过不等于任何GPU资格；任何JIT/NaN/capture/collective/数值失败如实留存，修订应使用新结果目录。
