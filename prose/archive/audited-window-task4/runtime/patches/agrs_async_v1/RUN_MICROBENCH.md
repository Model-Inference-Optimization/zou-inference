# 真实四卡 CUDA/NCCL 微基准

代码已完成 CPU 检查，尚未运行 GPU。只在自己的 torchrun worker 内调用 overlay.install，
不改共享 vLLM、sitecustomize、服务启动器或模型。主代理先释放并独占 GPU 4–7，确认
选用的 rendezvous port 可用；以下每次 `--output-dir` 必须使用新目录。

## 最短 canary（先执行）

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 \
/home/zoujiarui/aiinfra/.venv/bin/torchrun \
  --nnodes=1 --nproc-per-node=4 --master-port=29631 \
  /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/cuda_microbench.py \
  --mode eager --sizes '32,32,32,32;0,1,3,7' \
  --profiles unquantized --reducers noop --rounds 4 --warmup 2 \
  --output-dir /home/zoujiarui/aiinfra/task3/results/agrs-micro-canary-20261112-a
```

## 完整数值矩阵 + 原生 DBO hook 链 + 实际 trace

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 \
/home/zoujiarui/aiinfra/.venv/bin/torchrun \
  --nnodes=1 --nproc-per-node=4 --master-port=29631 \
  /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/cuda_microbench.py \
  --mode eager --rounds 50 --dbo --dbo-layers 3 --trace \
  --output-dir /home/zoujiarui/aiinfra/task3/results/agrs-micro-eager-20261112-a
```

默认矩阵：5 组 sizes（含 `[0,1,3,7]` 及零 token rank 轮换）× unquantized/deferred
× NoOP/Contiguous/Delegate，合计 30 组，每组单独 warmup 后做多轮同步/异步比对。
每轮改变输入值和路由 ids，并交替同步/异步执行顺序；同步和异步返回的 activations、
scales、top-k ids、weights 与最终 output 要求逐元素零误差。unquantized/deferred 另做
独立 token/rank 顺序和 RS 数学 oracle，避免两条路径共用 bug 蒙混过关。

`--dbo` 使用真实 vLLM `make_ubatch_contexts`、DBO comm/compute stream 和 threading events，
跑两个不同输入的微批及多层 prepare/finalize 链，覆盖下微批 hook 注册、下层 hook flush、
最后一个微批退出。它不是模型 V2 runner 或 speculative decoding 的验证。

trace 的通信与独立 GEMM 应位于不同流。`--independent-gemms`、
`--independent-gemm-size` 控制独立计算窗口，默认是两次 512×512 BF16 GEMM。
trace 用于验证“是否有实际 overlap”，不能由总时长推断 overlap。

## 图捕获重放 canary（独立进程）

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 \
/home/zoujiarui/aiinfra/.venv/bin/torchrun \
  --nnodes=1 --nproc-per-node=4 --master-port=29631 \
  /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/cuda_microbench.py \
  --mode graph --sizes '32,32,32,32;0,1,3,7' \
  --profiles unquantized --reducers noop --graph-replays 10 \
  --output-dir /home/zoujiarui/aiinfra/task3/results/agrs-micro-graph-20261112-a
```

graph 模式显式允许原型 graph path，先 eager 预热后台流和 CUDA/NCCL，再捕获整个
async prepare → synthetic experts → async finalize 的 fork/join 图。每次 replay 前
修改原地输入和 routing ids，并计算新的同步参考，防止捕获了陈旧数据却误判通过。
`--mode both` 可在同一进程逐组跑 eager 与 graph；初验建议独立进程，定位更清楚。

## FP8 和 router weight 边界（后续单独加）

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 \
/home/zoujiarui/aiinfra/.venv/bin/torchrun \
  --nnodes=1 --nproc-per-node=4 --master-port=29631 \
  /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/cuda_microbench.py \
  --mode eager --profiles fp8-static,fp8-token --rounds 20 \
  --output-dir /home/zoujiarui/aiinfra/task3/results/agrs-micro-fp8-20261112-a
```

若当前同步 FP8 static/zero-token 路径本身失败，失败仍保存，需要定位同步路径与异步
overlay 各自责任；不跳过案例或声称覆盖。量化模拟专家把 quantized code 直接转 BF16
以测试 dispatch/combine 接口，并不模拟真实量化 GEMM 的精度。

`--top-k 1 --router-weight-on-input` 可另测 input-side router weights。默认是 top-k 2，
权重 `[0.25,0.75]`，synthetic experts 每个 rank 和分支有不同系数，确保 combine 不能
退化成复制某个 rank 后仍通过。模型权重完全不参与。

## 证据与通过标准

每卡新建 `rankN.jsonl`（已有文件会拒绝覆盖），记录源码 SHA、torch/vLLM 版本、
GPU 映射、TP1/DP4/EP4、manager 类型、case、数值失败和完整异常栈。`--trace` 输出
`rankN.trace.json`。每个 check 通过 CPU process group 协调：某 rank 检查失败后所有
rank 都退出，避免一个 rank 继续下一次 collective 产生假 hang。

只在四个 rank 的末尾都出现 `complete/status=pass` 时接受微基准。graph/dbo 有 timeout
或异常时保留日志修复。这里的诊断时间包含 Python、分配和同步，不是模型吞吐；即使
全部通过，也不能把它写成 task3 正式 workload 成绩或模型输出正确性结论。

CPU-only 入口：

```bash
python3 /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/cuda_microbench.py --cpu-check
python3 /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/verify_cpu_contract.py
```

## 对齐的真实大小图重放 trace（新增）

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 \
/home/zoujiarui/aiinfra/.venv/bin/torchrun \
  --nnodes=1 --nproc-per-node=4 --master-port=29631 \
  /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/cuda_microbench.py \
  --mode graph --sizes '32,32,32,32' --profiles unquantized --reducers noop \
  --hidden-size 4096 --independent-gemm-m 128 --independent-gemm-k 4096 \
  --independent-gemm-n 2048 --rounds 1 --warmup 2 --graph-replays 1 \
  --trace --trace-schedule graph --trace-steps 8 \
  --output-dir /home/zoujiarui/aiinfra/task3/results/agrs-aligned-graph-h4096-i2048-20261112-a
```

原生 DBO 版本将 `--mode graph` 换成 `--mode eager`，并添加 `--dbo`、将
`--trace-schedule graph` 改成 `--trace-schedule dbo`，使用新 output-dir。
profiler 进入后先做 CPU-group barrier，再 GPU sync，避免 profiler 初始化跨 rank 错位。
graph 及 DBO 的 lazy 初始化、预热与同步数值参考均在 trace 窗口外准备，窗口内不 sleep。

区间分析（支持服务 `.pt.trace.json.gz`）：

```bash
python3 /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/analyze_overlap.py \
  /home/zoujiarui/aiinfra/task3/results/agrs-aligned-graph-h4096-i2048-20261112-a
```

## 模型集成开关与 DSpark auxiliary states

`startup.py.install_from_env()` 可由主代理的 task3 worker 启动钩子调用：

- `TASK3_AGRS_ASYNC=1` 安装此原型的 async prepare/finalize。
- `TASK3_AGRS_ALLOW_CUDA_GRAPH=1` 允许已过 canary 的 capture 路径。
- `TASK3_DBO_RECURSIVE_MERGE=1` 修 V2 `(hidden, [aux tensors])` 递归合并。
- `TASK3_DBO_RECURSIVE_MERGE_V1=1` 可选同时修 V1 合并。
- `TASK3_DSPARK_AUX_GUARD=1` 首个 dummy / real proposal 各诊断一次 aux 层数与 token rows。

主代理现有 sitecustomize 已通过 `TASK3_ENABLE_AGRS_ASYNC=1` 单独安装 AgRs 及其配置兼容
门禁时，不需要再设置 standalone startup 的 `TASK3_AGRS_ASYNC`。模型门禁修改和服务
管理仍归主代理，不由此目录的原型自行执行。

SpeculativeConfig.use_eagle() 包含 DSpark，因此 DeepSeek 的 MTP scratch buffer 会被创建。
在 DBO 中两个微批都从 buffer row 0 写起，不能把这个 buffer 当作完整 merged target states。
DSpark 正常从已合并的指定层 aux features 经 main_proj 得到 drafter context，不使用该
MTP fallback。aux guard 在空列表、错误结构、token rows 不足或层间 rows 不一致时，在
任何 draft context copy 前抛明确异常，避免错误兜底。缺失的指定层特征无法从最后层 MTP
residual 重建，静默“修补”最终 residual 会改变 DSpark 模型语义。
