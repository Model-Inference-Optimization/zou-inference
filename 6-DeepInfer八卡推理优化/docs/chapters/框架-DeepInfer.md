## 专题二：DeepInfer 推理框架如何执行这份模型

本章以固定提交 78f57c13f6425ab99d86fa1d9240c90bc69418dd 的 DeepInfer 仓库为依据。**上游 DeepInfer**提供引擎、调度、模型执行、SM120 算子及通信；**本项目**编写的是 online_server.py 网关、serve.sh 启动配置和 bench/ 评测脚本。要理解性能，先看一条请求如何穿过三个边界：HTTP 协议边界、引擎调度边界、GPU 算子和卡间通信边界。

### 官方部署图：一条生产请求会经过什么

![DeepInfer 固定提交的 doc/images/architecture_overview.png 原图。黑箭头为请求，蓝箭头为 KV 状态；VE、Prefill、Decode 分离和外部 KV 存储属于上游生产方案。](images/deepinfer-official-architecture.png)

按黑箭头：User Request 的 JSON 经 DeepSeek Recipe 转 token list 和 sampling parameters，Entrypoint 再按阶段交给 Vision Encoder Load Balancer、Prefill Load Balancer 和 Decode Load Balancer。VE 负责图像编码；Prefill 处理输入历史并建立 KV；Decode 逐 token 输出；两阶段各有 Expert-Parallel Load Balancer 把专家工作均衡到组内卡。蓝箭头是 KV 状态在 Prefill、Decode 与外部 3FS 存储之间流动。独立 Recipe、VE、P/D 集群、3FS 都不是我们这台八卡服务实际搭建的部件。本项目文本 C64 的实际入口是 FastAPI；tokenizer.apply_chat_template 和 tokenizer.encode 在 rank 进程里完成。

上游说明为何要分离 Prefill/Decode：长输入的 prefill 是并行计算密集阶段，通常主导首 token 时间；decode 每个请求逐步生成，关心每用户速度和总输出吞吐。分离后可以分别扩容、分别做负载均衡；也引入 KV 传输与缓存一致性问题。我们当前单机同引擎同时执行两阶段，故不能拿上游多集群架构的数字当本机实测。

### 实际部署图：八个 rank、一个 HTTP 网关

本项目路径是 HTTP POST /v1/chat/completions → FastAPI/Pydantic 验证模型名与参数 → Controller.submit 将请求按 round-robin 分给 rank 0–7 → 每个 rank 的 multiprocessing 命令队列 → chat template/tokenizer → DeepInfer llm_engine.add_request → engine.step → RequestOutput → 事件队列 → StreamingResponse 输出 SSE chunk。输入是 messages 和生成参数，输出是文本 token 片段、完成原因以及可选 usage。Controller.start 等八个子进程报告 ready 才开放健康状态；请求断流时送 abort。网关只支持 stream=true 和所需的 Chat Completions 子集，stop 序列会拒绝，并非上游 DeepSeek Recipe 的完整多协议实现。

为何用子进程？固定上游示例 examples/_config.py 在 create_llm 内按 rank 配 CUDA_VISIBLE_DEVICES，并延迟导入 CUDA/DeepInfer；rank 是一个具有自己 GPU 上下文、队列和引擎实例的 Python 进程。八 rank 在 EP=8 通信组里合作，不等于八份独立全量模型。每个 rank 的 max_num_seqs=64 是调度上限，前端的 64 并发是在线负载；二者不是同一个全局容量参数。

### 引擎一步：调度、前向、输出

上游 deepinfer/engine/llm_engine.py 的 step 首先调用 scheduler.schedule，从等待和运行中的序列挑下一步；它返回调度元数据与是否为 prompt_run。若是 prefill，可能以 chunked prefill 把 4K 输入分段放入 batch；若是 decode，处理活动请求当前步的下一个 token。之后 step 将元数据交给 worker 的 execute_model_step，在 GPU 上跑模型，再返回 RequestOutput。网关在下一次 step 前 clone 输出对象，因为上游池在后续 step 可能释放原对象。这一条对象生命周期规则是在线流服务正确性的关键。

算一个简化调度例子：若同一 rank 有三条各 4000 token 的新输入，max_num_batched_tokens=8192，一步无法让 12000 token 全部做完；调度会给本步一部分配额，剩下的留待后续步骤。这个 8192 是单步 token 预算，不是总上下文或 HTTP 每秒限制。真实排程还受 KV 空间、运行请求、decode 与抢占影响，不能仅凭 12000/8192 推算准确 TTFT。上游 _config.py 默认 chunked_prefill=True；项目六 create_llm 把该值保留。

### 模型算子与 SM120 适配

模型执行层把每一层拆成归一化、注意力、MoE 前馈和残差更新。主干源码 deepinfer/model_executor/models/deepseek.py 的 DeepseekModel.forward 先嵌入 input_ids，创建 CrossLayerRuntime 保留跨层 shared_hidden、索引和候选池，再循环层 0–39。deepinfer/model_executor/models/decoder_layer.py 的 DeepseekDecoderLayer.forward 先处理 mHC/Engram 与 attention 归一化，再跑 self_attn，最后执行 MoE MLP。它在 YoCo consumer 边界把 full metadata 切成 compact 视图；这是模型结构 CED 在引擎里落地的位置。模型章的图 3/4/5 分别对应这三个软件状态：跨层 encoder 输出、共享 KV/索引、候选池。

算子（kernel）是 GPU 上执行的一小段程序，输入是权重与张量，输出是新张量或更新缓存。一个 token 可能依次等待注意力索引、KV gather、矩阵乘、MoE dispatch、专家 GEMM 与 combine。SM120 是 RTX PRO 6000 的计算能力代号；固定上游 sm120_support.py 在初始化前拒绝它未覆盖的选项，例如 context_parallel_size>1 和 MTP varlen。项目配置 CP=1、MTP varlen=0。这里“能启动”说明本次路径可运行，不说明 SM120 所有算子和精度组合都已覆盖。

### EP 通信：token 真正怎样找到专家

serve.sh 显式设 DEEPINFER_SM120_EP_BACKEND=nccl。固定源码 nccl_ep.py 的 NcclEPBuffer.dispatch：各 rank 交换 token 与 top-k 专家选择元数据，将属于本地专家的 token 行整理为展开布局；各专家执行计算；combine 对同一来源 token 的专家输出加权归并，再送回来源 rank。输入 hidden 形状可概念化为 [本 rank token 数, hidden_size]，gate 产出 [本 rank token 数, 6] 的专家 ID 与权重；输出回到原 token 顺序。真正物理布局还包含对齐填充和可能的 FP8 scale。这里的 NCCL 是 GPU 集合通信库，all-gather 和 all-to-all 传输并不是 HTTP 网关 round-robin。

Cake MegaMoE 是上游为 SM120 提供的另一后端。sm120_support.py 的 auto 会按加载的 NCCL 版本选择；当前显式 nccl 保证对照时不悄悄换路。前期 Cake+nextn5 与 NCCL+nextn0 两个因素同时变化，不能从 509.59 对 1040.75 直接计算“通信后端提升”。EPLB（专家负载均衡）由网关进程启动的 setup_common_env(enable_eplb=True) 开启；若热点专家集中于少数卡，复制/重排专家可以减少慢卡等待。没有逐专家计数和时间线时，只能讲机制，不能报其收益。

### YoCo 与 DSpark：开关如何映射到模型

YoCo compact 由环境变量 DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact 和 KEEP_TOKENS=140 驱动。上游 yoco.py 的 get_consumer_view 只留下需要的 query 索引、位置与缓存映射；DeepseekModel.forward 在第一个 consumer 层替换 metadata，decoder_layer.forward 再把隐藏状态和残差 gather 到紧凑布局。保留完整元数据给需要 full-source 的分支，避免因只删张量行而破坏跨层状态。这是为什么质量验证必须比较 mask 与 compact 的数值和答案，而不能只看 128/128 请求完成。

DSpark/MTP 的入口是 DEEPINFER_USE_NEXTN_DECODE。当前设 0，因此 C64 中没有草稿候选带来的接受率收益；nextn>0 需要同时看草稿成本、接受长度、验证次数和每步负载。服务 create_llm 的 lookahead_tokens 最多传 1，与 nextn 的草稿候选数不是同一个概念。官方离线脚本可把全部草稿假设接受来换算速度，那是诊断上界，不是测到的在线 output token/s。

### 官方性能图如何读，为什么不能照搬分数

![DeepInfer 固定提交 doc/images/prefill_pareto.png 原图：横轴单步 prefill 延迟，纵轴每 GPU 非缓存输入吞吐，点标签是每 DP rank 的 prefill batch token 数。](images/deepinfer-official-prefill-pareto.png)

这张图对应上游 EP4/DP4、上下文 131072 和 384+32 物理专家条件。batch 从 4096 增到 65536，图中吞吐升高但单步延迟也增加，是典型 Pareto 权衡。我们是 EP8/DP8、约 4K 输入的在线 C64，不能取图上约 60K–90K prefill tokens/s/GPU 同 1146 output tokens/s 比较。该图告诉我们为什么 4096、8192、16384 的上限不保证单调优化用户 TTFT：更大单步批可能提高矩阵效率，也可能增加排队。

![DeepInfer 固定提交 doc/images/decode_pareto.png 原图：横轴每用户解码速度，纵轴每 GPU 总输出吞吐，点标签是每 DP rank 同时解码的请求数。](images/deepinfer-official-decode-pareto.png)

这张图对应上游 EP64/DP64、131072 上下文和固定 nextn=3、假定每草稿 token 75% 接受的条件。随着每 rank 请求数增加，单用户速度下降，而卡的总体吞吐上升。项目六是 EP8、nextn=0、在线端到端服务与不同上下文，曲线不能作为本机 SOTA；它说明需要同时报总吞吐、TTFT 和每请求 Decode TPS，避免只优化一项指标让另一项恶化。

### 性能定位应从哪一层下手

先确认服务层：八 rank ready、HTTP 错误率、SSE 首片段、队列等待与 CPU 分词时间。再看引擎层：prefill/decode 调度占比、活动序列数、KV 占用、batch token 实际分布、是否有抢占。最后看 GPU 层：attention/索引 kernel、专家 GEMM、EP dispatch/combine、PCIe 传输和 GPU 空闲间隙。现有归档是在线聚合结果，缺逐请求时序与完整 profiler，故只支持“在所述配置测得约 1.15k 输出 tok/s”，不足以确定最终瓶颈，更不足以宣称超越社区 SOTA。
