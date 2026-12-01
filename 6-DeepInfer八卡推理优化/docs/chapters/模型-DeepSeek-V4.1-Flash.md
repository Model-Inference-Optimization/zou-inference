## 专题一：DeepSeek-V4.1-Flash 模型结构

本章以 DeepSeek-AI 官方《DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression》技术报告第 2 节及其图 3–5 为主线，并以服务器权重目录的 config.json 核对维度。先分清两个名字：**DeepSeek-V4.1-Flash 是模型**，决定网络怎样把输入 token 变成下一 token 的概率；**DeepInfer 是运行模型的软件框架**，负责加载、排程、分布和调用算子。本项目没有训练或改造模型权重。

### 模型全景：40 层为何分成两半

![官方技术报告第 7 页图 3：DeepSeek-V4.1-Flash 的 20 层 causal encoder、20 层 decoder、CSA2、MoE、Engram、Single-Pass mHC 与 DSpark。图像截取自原 PDF，仅去掉页内其他正文。](images/model-figure3-architecture.png)

从图下方向上读：文本经 tokenizer 转 token ID，再经 Text Embedding 查表得到向量；图像输入先经 Vision Encoder 和投影成为 Vision Embedding，再与文本一起进入主干。图左是 20 层因果编码器（causal encoder），图右是 20 层解码器（decoder）；两边的层仍受自回归因果约束，并非机器翻译里可双向看未来的传统 encoder。图中每个注意力块之后都有 MoE（Mixture of Experts，混合专家）前馈层；前两层只用 SWA（Sliding Window Attention，滑窗注意力），后续出现 CSA2（Compressed Sparse Attention 2，第二代压缩稀疏注意力）。本项目 C64 是纯文本，图像分支未进入这轮压测。

官方报告给出的模型规模为 552B 主干参数加 196B Engram 参数，其中 B 是十亿；报告称 prefill 每 token 激活约 8B 参数、decode 约 16B。总参数量与每 token 激活量不同：MoE 有大量备选专家，每个 token 只取少数。报告数字属于模型架构；不能用它推断本机实际占用内存，后者还依赖权重精度、复制、缓存与运行时缓冲。服务器 text_config 对得上 40 层、hidden_size=5120、384 路由专家、top-6、一个共享专家、最大位置 1048576；最后一项是配置上限，本服务 max_model_len=32768，本次 C64 输入约 4K。

### CED：为何 decode 的上层仍能读长历史

CED（Causal Encoder–Decoder，因果编码器—解码器）借鉴 YoCo 的缓存复用：编码器处理完整历史；解码器的**全局 KV**（Key/Value，键值）不必从各解码层对全段历史的隐藏状态逐层生成，而是从编码器末层隐藏状态用各层自己的投影得到。图 3 左侧顶部 Enc. Hidden States 横向连到右侧，就是这条跨层数据通道。它让长前缀的 prefill 避开几乎一半层对全段历史的完整前向。报告的复杂度示意为 O(NL) 变成 O(NL/2 + wL/2)，其中 N 是输入长度、L=40 是层数、w 是滑窗长度；当 N 远大于 w 时接近 O(NL/2)。这只是主导项估计，不等于实测总耗时严格减半。

解码器仍需自己的局部 SWA KV，因此不能把“上半层跳过”理解为完全不算解码器。报告用 bounded replay（有界回放）只对最近窗口附近 token 补算其局部状态。本项目上游的 YoCo compact prefill keep=140，对应窗口 128 再加安全余量；这是具体推理实现选择，不能把论文的 w=128 直接写成保留恰好 128。沿着一次 4096 token 请求理解：编码器看到完整历史，解码器长历史的全局 KV 来自编码器输出；末尾短区间仍经过解码器用于建立局部状态；之后逐 token decode 继续运行解码器。

### CSA2：全局稀疏读取、跨层复用与三个模式

![官方技术报告第 10 页图 4：CSA2 Full、Reindex、Reuse 三种模式。绿色在本层计算，黄色复用前层 main KV/indexer K，红色复用前层 Top-K 下标。](images/model-figure4-csa2-modes.png)

把图中的 Q（Query，查询）当作“当前 token 想找什么”，KV 当作“历史 token 存了什么”。每层都算自己的 Main Q 和局部 SWA KV；远距离历史则由轻量 indexer（索引器）先打分，挑选 Top-K 的 Main KV，然后把选中的全局 KV 与局部滑窗 KV 拼接，送入真正的注意力核心。此处 Top-K 选择的是历史 KV 条目，不是 MoE 的 top-6 专家，这两个 top-k 属于不同计算节点。

Full 模式：本层计算 Main KV、Indexer K 和 Indexer Q，并产生新的 Top-K 下标。Reindex 模式：沿用最近 Full 层的 Main KV 与 Indexer K，但重新算本层 Indexer Q 和新的 Top-K，允许检索结果变化。Reuse 模式：连最近一次 Top-K 下标也复用，只做本层 Main Q、SWA KV 与注意力。图 4 的绿、黄、红三色正是“本层算”“前层缓存”“前层索引”的图例。跨层共享减小 KV 存储量与索引计算量，代价是层间依赖和索引复用的约束。配置中的 kv_source_layer_ids=[2,8,14,20]、index_source_layer_ids=[2,8,14,20,24,28,32,36] 提供可核对的静态来源；具体模式及图中重复次数以报告和固定上游 builder 为准。

报告把压缩比 m=2 理解为多输入位置汇成一个压缩 KV 条目的配置；m=1 则保留单位置粒度。我们不能把 config.json 的 compress_ratios 列表直接求平均，称作真实 KV 压缩倍率：还要考虑共享层、局部 SWA、FP4 编码和索引缓存。报告说明 CSA2 去掉早期 CSA 的重叠压缩窗口，并从 Main KV 投影 Indexer K，从而简化两条计算链。对用户感知的 TTFT 而言，短前缀、调度、通信和服务协议可能掩盖这些结构收益，所以必须在实际 C64 测量。

### 分层索引：先粗筛块，再精筛位置

![官方技术报告第 11 页图 5：解码器第一 Full 层扫全历史并构造候选块池，后续 Reindex 层只在池内选最终 Top-512。](images/model-figure5-indexer.png)

图 5 每个小方格是一段历史中的一个位置，蓝色矩形是一组连续位置构成的 block，绿色格是最终入选位置。解码器首个 Full 层仍扫描全部可见历史，用每块最高分选出候选块；后续 Reindex 层只扫描这个 shared candidate pool（共享候选池），各自从池中选 Top-512。权重配置为 candidate_topk_blocks=2048、candidate_block_size=8，故最多约 16384 个候选位置进入后续搜索，然后每层再取 512。16384 是候选搜索域的配置乘积，不是最终注意力读取的历史 KV 数。固定候选池大小时，后续层的索引工作量不随整段上下文继续线性增长；首个 Full 层的全段扫描仍在。

### MoE、mHC、Engram 和 DSpark 分别做什么

MoE 路由器把隐藏向量送往 384 个路由专家中的 6 个，并加共享专家。一个专家可看作两层前馈矩阵和非线性变换；路由得分控制各输出的加权和。专家计算和注意力是同层的不同部分。项目八卡 EP=8 把专家分到 GPU，上游框架再把 token 送往专家所属卡；模型设计并没有指定项目必须使用 NCCL 或 Cake，那是框架部署决策。

Single-Pass mHC（多流超连接的单遍实现）在相邻 Transformer 块之间维护多条残差流。普通残差只有 x 加 F(x)；mHC 可以为同一 token 保留 n 条流、以数据相关系数混合输入和输出。报告给出多遍版本的激活读写约 (4n+4)d，单遍目标约 (2n+2)d，其中 n 为残差流条数，d 为单流宽度；本模型 hc_mult=4。Single-Pass 的要点是把输入混合系数的依赖移到前一块，从而合并内核并减少激活搬运。这里的“减半”是报告对该子路径激活流量的分析，不是本机端到端吞吐提升倍数。

Engram 是条件记忆查表：由相邻 token 的 n-gram 经过压缩与哈希，取出外部大表的向量，再以门控注入层 1 和 14。报告给出两处合计 196B 参数；实现上表可驻留主机内存，GPU 前向与取表形成新的 CPU 内存及传输压力。本项目没有单独测出 Engram 命中率或其传输开销。DSpark 是草稿模型，用三个 Transformer 块给多个位置提出候选，并用置信度估计控制验证长度；它服务于 speculative decoding（投机解码）。本次环境 nextn=0，故不能把图右 DSpark 视作当前 C64 的提速来源。

### 低精度 KV 与质量边界

官方报告称 Main KV 使用约 4 bit 的 E2M1 数值与每 16 通道一个 E4M3 缩放量，SWA KV 保留 FP8；索引器部分采用 MXFP4 形式。FP4/FP8 是低精度浮点编码，输入是待存储的张量、输出是压缩后的缓存，读取时需还原或适配内核。报告使用量化感知训练处理误差。模型卡宣称的质量来自官方评测，本项目只验了请求完成和吞吐，尚无 mask/compact 数值等价或任务质量回归，因此不能说“优化完全不影响答案”。
