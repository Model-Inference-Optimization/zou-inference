# 023 — 长程执行日志（15h，目标单流 ≥300，冲刺 330）

基线锚点（PDL，b12x + DSpark K=5 + TP4 + cudagraph 1536 + fp8 KV + max_model_len 163840）：
window 271.7 / decode 278.9 / TTFT p99 54ms / CV 1.00% / accept 45.7%
每步 ~11.78 ms，每步产出 1+5×0.457 = 3.285 token。

## 规则
单变量；--workload code；每轮换 seed；prefix_cache 增量=0；报五数（window/decode/TTFT p99/CV/accept）。
只用 GPU 4,5,6,7；不改 models/ 与 start-baseline.sh；不 rm -rf。
每轮：优化 → 测量 → 归因 → 文档 → 下一轮。

## Round 0 — 锚点确认（未改代码，重启到 PDL 锚点）
- 2026-11-02 22:14 测 3 轮 `anchor_pdl_check`
- window 270.8 / decode (待算) / TTFT p99 57ms / CV 1.4%
- 结论：干净，与 271.7 基线一致。CV 1.4% 在噪声带内。

## Round 1 — 草稿层补 aux stream 重叠（进行中）
- 改动：`vllm/models/deepseek_v41/nvidia/dspark.py`
  `DSparkDeepseekV4Model.__init__` 创建 `aux_stream_list = [torch.cuda.Stream() for _ in range(3)]`，
  传给 `DeepseekV4DecoderLayer(aux_stream_list=...)`。其余一字未动。
- 备份：`archive/dspark.py.bak-pre-streamoverlap`
- 机理：草稿层此前无 aux stream，attention 的两个轻量输入投影（compressor kv_score、indexer weights）
  与 fused wqa/wkv GEMM 串行，7 次/步 AllReduce 完全暴露（77µs/次）；target 层有 3 个 aux stream（17.6µs/次）。
- 预期：藏掉草稿注意力输入投影的 AllReduce 延迟，+2~4%。
- 硬件注：RTX PRO 6000 = sm_120，`supports_mhc_overlap` 因 `is_device_capability_family(100)` 为 False，
  所以 target 也只有 aux_stream_list 重叠（mhc_stream=None）；本补丁只加 aux_stream_list，与 target 一致。

## Round 1 更正 — 补丁打错了目录（CRITICAL）
- 发现：运行模型架构是 `DeepseekV4ForCausalLM`（checkpoint `architectures`），注册表
  `model_executor/models/registry.py:96` 映射到 `vllm.models.deepseek_v4`；DSpark 草稿
  注册名 `DSparkDraftModel`（registry:645）也指向 `deepseek_v4`。
- 上一轮 aux stream 补丁打在了 `deepseek_v41/nvidia/dspark.py`（死代码，模型从未 import）。
- 024 trace 的 python_function 栈确认运行时路径是 `vllm/models/deepseek_v4/nvidia/dspark.py`
  （`combine_hidden_states` 在 L189/L395，20 次/步）。
- 结论：Round 1 的 r1_draft_stream（window 271.44 / decode 278.55，标称"中性"）作废——
  补丁从未生效，测的仍是干净锚点。机制（草稿层缺 aux stream 导致 7 次 AllReduce 暴露）仍然成立。

## Round 2（原 Round 1 重做）— 草稿层补 aux stream（正确目录）
- 改动：`deepseek_v4/nvidia/dspark.py` 在 `self.layers` 创建前加
  `aux_stream_list = [torch.cuda.Stream() for _ in range(3)]`，并传入 `DeepseekV4DecoderLayer`。
  target 层（model.py:1321）已有相同 3 个 aux stream，草稿层此前缺失。
- 备份：`archive/dspark_v4.py.bak-pre-streamoverlap`。
- 单变量：仅此一处代码改动，其余与 `start-b12x-mhcpdl.sh` 完全一致。

## Round 3 — r2_anchor_6 锚点（6 轮，干净）
- window 271.24 / decode 278.29 (1000/tpot 3.593ms) / TTFT p99 55.6ms / CV(见 runs.csv) / accept 45.7%
- 这是后续所有实验的对比锚点。

## Round 4 — 024 归因（当前配置新鲜 trace，20 步，每步 ~11.8ms）
- target_execute kernel_sum 307.1ms/20=15.4ms，union 236.4ms/20=11.8ms（3.6ms/步流重叠）。
- 更正 018/020 的 bf16 wmma 口径：`other_matrix_named` 120.7ms 里大头是 MoE tiny_decode
  Phase1+Phase2（30.75+25.30=56.05ms）+ silu(13.85ms)，它们名字含 "cutlass" 被误归到
  "other_matrix_named"。真 bf16 wmma GEMM ≈ 1.76ms/步（cutlass bf16 16x16_128x2 0.74 +
  32x32_64x1 0.56 + s16 16x16_128x2 0.26 + 32x32_128x2 0.15）。
- 每步真构成（target_execute，kernel_sum 口径）：
  MoE tiny_decode 2.80 / AllReduce 2.79 / deep_gemm fp8_fp4 2.34 / bf16 wmma 1.76 /
  attention 0.92 / mhc 0.83 / split_k_reduce 0.77 / quantization 0.71 / 其他 ~0.6。
- MoE tiny_decode 带宽复核：41 层 × ~36 (token,expert) 对 × 3MB fp4 ≈ 4.4GB/步，2.8ms 对应
  ~1.57TB/s ≈ 88% 峰值（Phase 0 测得 M=6 上限 1136GB/s=63%）。MoE 已接近 roofline，剩余空间小。
- draft_propose ≈ 1.5ms/步，且 dspark_target_layer_ids=[40,41,42]（末三层），草稿严格串行
  无法跨步重叠；唯一落点是层内流重叠（Round 2 重做）。

## 排队实验（按证据强度）
1. Round 2 重做（aux stream 正确目录）——进行中。
2. bf16 wmma 定向（1.76ms/步）：markov_w2[256→129280]、main_proj[12288→4096]、
   context_wkv_proj、indexer weights_proj、compressor fused_wkv_wgate。
3. split_k_reduce 融合（0.77ms）、quantization 融合（0.71ms，798k 次小 kernel）。

## Round 2 收口 — 草稿层补 aux stream（正确目录）结果 + 回滚
- 2026-11-02 23:25 收口（上一位 agent 已测完，此处补记）。
- 测量（6 轮，--workload code，prefix_cache 增量=0）：
  - `r2_auxstream_v4`（补丁生效）：window 268.79 / decode 275.61 / TTFT p99 54ms / CV 1.25% / accept 45.07%
  - `r2_anchor_6`（干净锚点）：window 271.24 / decode 278.29 / TTFT p99 55.6ms / accept 45.7%
- 判定：**中性偏负（−0.9% window / −1.0% decode），回滚**。
- 已回滚：`dspark.py` 恢复为 `archive/dspark_v4.py.bak-pre-streamoverlap`（diff 已确认 IDENTICAL）。
- 归因：草稿层补 aux_stream_list 后，7 次/步的草稿 AllReduce 理论上应被流重叠，
  但实测不升反降。可能原因：① 草稿 GEMM 本身太小，aux stream 的 event 同步开销大于重叠收益；
  ② 草稿层处于严格串行段（draft 依赖末层 aux hidden），流重叠只省"层内并行"，不省"跨步串行"；
  ③ dspark_target_layer_ids=[40,41,42]，草稿层内并行度本就不足。
  结论：**"藏 draft"这条线在层内流重叠方向上已到头**（round1 错目录 + round2 正确目录均负），
  后续 draft 优化只考虑"消 draft 内核本身"（如 hc_head relu bf16 转 fp8），不再尝试流重叠。

## 下一轮（接手后规划，按证据强度）
1. 修复 024 脚本 draft scope 写错（dflash 而非 dspark）。
2. 重启到干净锚点（当前内存里仍是 Round 2 补丁）。
3. bf16 wmma 定向：目标层 = indexer.weights_proj[64,4096] + indexer.compressor.wkv/wgate[256,4096]
   + compressor.wkv/wgate[1024,4096] + head.weight[129280,4096]，quant_config=None 改 FP8，
   接受率 ≥42% 校验。
4. 若 bf16 量化无效（aux stream 已重叠 → 不占关键路径），转 deep_gemm dense GEMM / split_k_reduce 融合。

## Round 5 — 稳态归因收口 + tiny_decode 机理定位（2026-11-03，未改配置）
锚点（PDL 干净，`anchor_pdl_reconfirm` 6 轮）：window 270.3 / decode 277.1 / TTFT p99 56.6 / CV 1.06% / accept 45.3%。

### 稳态每步构成（末 40% decode，墙钟 ~11.0ms/步，028 重跑 union 口径）
moe_tiny 2.89 / deepgemm_fp8fp4 2.23 / other 1.79 / bf16_wmma 1.75 / allreduce 1.39 / mhc 0.81 /
attn 0.79 / splitk 0.79 / quant 0.71 / relugemm 0.32（合计 ~13.5ms，其中部分跨流重叠）。

### 三个新结论
1. **AllReduce 与 heavy 计算 0% 重叠**（`covered_by_heavy=0.00ms`）。78 次小 AR/步（~0.02ms/次）全暴露，
   另有 prefill 边界 8 次大 AR（合计 10.33ms，stream19）。换实现已穷尽（CUSTOM/FLASHINFER/PCIE_IPC 全负），
   唯一出路是"减次数/藏进 heavy"，当前藏的空间未利用。
2. **tiny_decode 是 CUDA-core fp4 GEMV，不是张量核**。`tiny_decode.py` 用 `fp4_dot4_sum_f32acc`
   + `ld_global_nc_v4_u32` 手写点积；trace 实测每 kernel 30–60µs、86 次/步，总带宽 ~2%（39 GB/s/卡），
   是延迟受限而非带宽受限。这与 Phase 0「M=6 单 GEMV 1136GB/s=63%」的差异在于：tiny_decode 把 36 个
   (token,expert) 对拆成 36 个独立 M=1 GEMV，每个只读 ~2MB，无法摊薄。
3. **compact micro / dynamic 路径用的是 MXFP8 张量核**（`gemm_engine=MXFP8_QMMA`，tile_n=128），
   但 fp4_e8m0_k32 只对 `n%128==64` 放行 compact micro；我们 n=1024（n%128==0）落到 tiny_decode。
   动态路径（M16 tile，36 routed_rows→3 个 M16 共 48 行、12 死行=25% 浪费）对 n%128==0 可直接使用。

### 判据与下一步（按性价比）
- 最高优先：`B12X_W4A8_TINY_DECODE=0`（单变量，强制 backend=dynamic 走张量核）。预期即便 25% 死行，
  张量核也应显著快于 CUDA-core GEMV。判据 window ≥274（+1σ）保留。
- 次优：若 dynamic 胜出，进一步尝试放行 compact micro 到 n%128==0（消除 25% 死行，需动权重布局门）。
- 纪律：一次只改一个变量；每轮换 seed；prefix_cache 增量=0；--workload code；accept≥42% 校验。

## Round 6 — 关 tiny_decode 强制 dynamic 张量核（B12X_W4A8_TINY_DECODE=0）— 负结果，回滚
- 单变量：`scripts/start-b12x-tinyoff.sh` = mhcpdl + `export B12X_W4A8_TINY_DECODE=0`（其余一字不动）。
- 机理（Round 5 假设）：tiny_decode 是 CUDA-core fp4 GEMV（延迟受限，86 次/步×30-60µs，带宽仅 2%），
  关掉它让 verify 步（m=6, topk=6 → 36 routed_rows）落到 dynamic M16 张量核（MXFP8_QMMA，tile_n=128，
  36 行→3×16=48 行，12 死行=25% 浪费），预期"张量核即便 25% 死行也应显著快于 CUDA-core GEMV"。
- 测量（6 轮，--workload code，prefix_cache 增量=0）：
  - tinyoff_k5：window 252.5 / decode 258.6 / TTFT p99 59.4(首轮 79 热机) / CV 1.48% / accept 45.0%
  - 锚点 anchor_pdl_reconfirm：window 270.3 / decode 277.1 / TTFT p99 56.6 / CV 1.06% / accept 45.3%
- 判定：**−6.6% window / −6.7% decode，负结果，回滚**。accept 45.0%≈45.3% → 数值正确，纯速度差。
- 归因（推翻 Round 5 假设）：tiny_decode 的"精确 36 行、每 (token,expert) 对独立 M=1 GEMV"在此 m=6
  验证步下**优于** dynamic M16 分组 GEMM。原因：① 动态路径需要先把激活量化成 MXFP8（per-token scale），
  ② grouped routing 的 scatter/gather 与 3 个 M16 tile 的调度开销，③ M=16 tile 对 36 行的分组 GEMM
  摊不薄 launch 与 tensor-core 前置延迟。三者加起来吃掉了张量核的计算优势。
- 结论：**MoE 验证步 2.89ms 在"tiny_decode 精确行"这条路上已近地板**；换张量核路线的唯一剩余候选是
  compact micro 放行 n%128==0（0 死行、免 grouped routing），但那是动 b12x 权重重排的多文件改动，
  且 dynamic M16 已低于 tiny_decode 6.6%，compact micro 需反超 7% 才有意义，先降级为备选。
- 下一步：回滚到干净锚点 → 对 deepgemm(2.23) / other(1.79) / bf16_wmma(1.75) 做 launch correlation
  （归到 target / draft / 具体层），定下一个靶。

## Round 7 — 放行 compact micro 到 n%128==0（_impl.py 4 处门控）— 中性偏负，回滚
- 单变量：`_impl.py` 把 fp4_e8m0_k32 的 compact-micro 放行条件从 `n % 128 == 64` 松弛为
  `n % 128 in (0, 64)`（4 处：2503 / 3756 / 7222 / 7309）。其余一字不动。备份
  `archive/_impl.py.bak-pre-n128compact`。
- 机理（Round 5/6 收束后的最后一条 MoE 张量核路线）：verify 步 m=6 → 36 routed_rows、n=512
  （TP4，n%128==0）此前被门控挡在 tiny_decode；放行后应走 compact micro MXFP8_QMMA
  （exact N128 tiles、0 死行、免 grouped routing），预期 +1.3ms/步 → decode 310+。
- 测量（6 轮，--workload code，prefix_cache 增量=0）：
  - n128compact_k5：window 267.7 / decode 274.5 / TTFT p99 55(首轮 73 热机) / CV 0.85% / accept 44.8%
  - 锚点 anchor_pdl_reconfirm：window 270.3 / decode 277.1 / TTFT p99 56.6 / CV 1.06% / accept 45.3%
- 判定：**−0.96% window / −0.94% decode，中性偏负，回滚**。accept 44.8%≈45.3% → 数值正确，纯速度差。
- 归因：compact micro（MXFP8 张量核、0 死行）在 m=6 验证步下仍不敌 tiny_decode 的精确行
  CUDA-core GEMV。结合 Round 6（dynamic M16 −6.6%），三条张量核路线（dynamic M16 / compact micro
  n%128==0）全部负/中性。根因：m=6 时 36 个 (token,expert) 对的 GEMM 太小，MXFP8 激活量化
  （per-token scale）+ 权重重排 + tensor-core 前置延迟 > 张量核节省的计算时间。
- 结论：**MoE 验证步（2.89ms）在 b12x 内已无可挖空间，此路封死**。下一个靶转向
  deepgemm(2.23) / other(1.79) / bf16_wmma(1.75) 的 launch correlation，归到 target/draft/具体层。

## Round 8 — weights_proj N=64 → N=128 零填充（patch_n128/sitecustomize.py）— 正结果，保留
- 单变量：`scripts/start-b12x-n128pad.sh` = mhcpdl + `PYTHONPATH=patch_n128`（import hook 把
  `DeepseekV4Indexer.weights_proj` 的 bf16 GEMM 零填充到 N=128，forward 切片回 64，懒构建 pad 权重）。
  其余 flag 一字不动；不改 vllm 源码、不改权重。
- 机理：微基准 M=6/K=4096/bf16 下 N=64 的 F.linear 35.2µs 比 N=128 15.2µs 慢 2.3×（tile/mma 对齐差）。
  `weights_proj = ReplicatedLinear(4096, 64, quant_config=None)` 每步在 aux stream 1 上跑，是 031 trace
  里 `grid=(4,1,1)` 的 bf16 wmma kernel（avg 36.7µs × 65877 calls）。FP8 化此层已被否（tiny-M fp8 更慢）。
- 测量（6 轮，--workload code，prefix_cache 增量=0）：
  - n128pad_k5：window 279.4 / decode 286.9 / TTFT p99 54 / CV 1.6% / accept 45.6%
  - 锚点 anchor_reconfirm2：window 268.5 / decode 275.1 / TTFT p99 54 / CV 1.3% / accept 45.1%
- 判定：**+4.1% window / +4.3% decode，正结果，保留**。accept 45.6%≈45.1% → 数值正确，纯 kernel 收益。
  每步实际省 ~0.15ms（3.635→3.485ms tpot），低于理论 0.42ms → aux stream 已把该 GEMM 藏掉一部分，
  与预测一致；剩余收益来自把 N=64 的严重 misaligned tile 修成 N=128。
- 归因：bf16_wmma 类里 N=64 的 `16x16_128x2` 单 kernel 是"临界路径上暴露 + misaligned"的双重损失；
  零填充几乎零成本（多算 64 个零列）却让 cutlass 选中对齐的 tile。下一靶转向 deepgemm(2.23) /
  other(1.79) / 剩余 bf16_wmma(~1.6)，先 re-trace 当前配置定靶。
