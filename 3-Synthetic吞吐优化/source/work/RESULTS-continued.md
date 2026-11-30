# Synthetic C64 续测结果

保留配置：10 秒 cohort 上限、NCCL 8 通道、关闭可选 CPU KV offload，原 BalancedK4Scheduler。四轮正式测试加预热全部零失败。

| 轮次 | 窗口 tok/s | 含排空 tok/s | 成功/失败 | TTFT均值 ms |
|---|---:|---:|---:|---:|
| cohort10s-nooffload-001/synthetic-c64-01 | 2195.82 | 2232.21 | 299/0 | 3197.3 |
| cohort10s-nooffload-001/synthetic-c64-02 | 2235.03 | 2252.78 | 297/0 | 2997.6 |
| cohort10s-nooffload-001/synthetic-c64-03 | 2223.10 | 2256.45 | 297/0 | 3271.0 |
| cohort10s-selected-001/synthetic-c64-01 | 2227.12 | 2239.23 | 296/0 | 3129.6 |

四轮窗口均值 2220.27 tok/s，样本 CV 0.77%；含排空均值 2245.17 tok/s。合计正式成功 1189，正式及预热失败均为 0。

此前 NCCL8 + offload 三轮窗口均值 2209.84、CV 2.27%；关闭 offload 后四轮均值仅约高 0.47%。非交错测量、样本有限，不能认定稳定的因果收益。窗口峰值仍是开启 offload 时的 2262.83，本轮没有大幅突破。合批上限由原5秒升到10秒的配置平均 TTFT 约3.0–3.3秒，高于5秒配置约2.46–2.53秒。

NCCL4 首轮 1854.74/1932.48，零失败，未保留。同期 NCCL16 对照2146.63/2308.55，有1个 awaiting_headers 断连，两个口径没有一致改善，失败完整保留。

新增 partial_prefill 调度候选将部分 rank wall_age_release 的新 prefill quota 从2限制到1；CPU门禁3328个决策、1152个实际调度案例、72个四进程周期通过。GPU首轮2208.55/2180.65，有1个 awaiting_headers reset、服务无ERROR；未显示收益，撤下。不能把网络错误直接归因于调度规则。

计时与工作负载：synthetic-v1，C64，实际输入4100、输出1024，cache0，温度0；warmup30s/measure120s/drain120s。窗口吞吐=截止前成功请求输出token/120s；含排空=正式成功输出token/首正式派发到最后正式请求结束跨度，失败尾部也计入分母。所有完成轮次8份产物SHA与raw两口径均审计。本次仅C64筛选，没有完整五档或三类suite成绩。

软件：DeepSeek-V4-Flash-0731；vLLM 0.34.0rc1.dev302+gbe47189f3；TP1/DP4/EP4；B12X EPv2、DSpark K4、FP8 KV、DBO。runner SHA 6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392。历史2162来自不同runner，不直接计算相对历史的优化增益。

当前服务：cohort10s-selected-001，PID 3574412，端口18011，GPU0–3。最终确认轮完成，四rank running/waiting均0，模型仍加载并占显存；没有排队后续实验。GPU4–7未操作。

原444文件与共享来源最终校验均无漂移。权重、共享虚拟环境、task4/docs/state.json未修改。原RESULTS.md保留当时结束状态，以本文件和records/continued-final-audit.json为最新现场。

全部原始结果在 results/<service>/synthetic-c64-*/；当前配置 configs/cohort10s-selected-001.json。


## 3000 tok/s目标追加

# Synthetic C64 优化续测

## 配置对比

| 配置 | 窗口 tok/s | 含排空 tok/s | TTFT ms | TPOT ms | 错误 |
|---|---:|---:|---:|---:|---:|
| cohort10s-nooffload-001 #1 | 2195.82 | 2232.21 | 3197.3 | 20.48 | 0 |
| cohort10s-nooffload-001 #2 | 2235.03 | 2252.78 | 2997.6 | 20.44 | 0 |
| cohort10s-nooffload-001 #3 | 2223.10 | 2256.45 | 3271.0 | 20.40 | 0 |
| cohort10s-selected-001 #1 | 2227.12 | 2239.23 | 3129.6 | 20.51 | 0 |
| cohort30s-001 #1 | 2364.91 | 2357.78 | 3849.3 | 18.70 | 0 |
| cohort30s-001 #2 | 2357.54 | 2378.46 | 3964.7 | 18.91 | 0 |
| cohort30s-selected-001 #1 | 2290.30 | 2332.28 | 3856.8 | 19.03 | 0 |
| cohort30s-selected-001 #2 | 2349.97 | 2330.90 | 4087.4 | 18.70 | 0 |
| cohort60s-001 #1 | 2362.34 | 2249.18 | 4040.7 | 18.76 | 0 |

30s恢复配置两轮均值 2320.14 tok/s；窗口样本CV 1.82%。60s只测一轮，无增益证明。

当前 30s 合批 + NCCL8 + 关闭 CPU KV offload；工作负载与原 runner 不变。30s组平均TTFT明显高于10s；对首轮单轮数据不能宣称达成优化因果性。正式测试仍远低于3000。

## JIT 干扰

恢复确认轮首批请求触发了4个新 Triton kernel JIT（_dsv4_topk_kernel、_gumbel_sample_kernel、_map_kernel、ComputeGlobalTopkIndicesAndLensKernel.kernel），且发生在正式窗口。该轮2290.3/2332.3不能作为干净暖态性能结论。synthetic-c64-03 的原始 artifacts已审计；有机会用当前服务做无 profiling、完全空闲后的下一轮基线复测。

## 当前状态

服务 3640512 位于127.0.0.1:18011，GPU0–3，worker PIDs 3642129, 3642127, 3642128, 3642126；队列 running/waiting 均0，模型仍占显存。GPU4–7未操作。

444个实验复制源及其task4共享源校验均无漂移。candidate uniform_k4_dbo仍待CPU/GPU门禁，不要启用。

计分口径保持：窗口=正式截止前成功输出token/120s；含排空=成功正式输出/首个正式dispatch至最后正式请求结束跨度。profile SHA、runner SHA见 records/continued-final-audit.json。


## 当前目标与进展

用户目标已明确更新为 Synthetic C64 3000 tok/s。当前最优经重复验证的窗口吞吐约2361 tok/s（30s cohort两轮），含排空约2368 tok/s。与先前两轮10s窗口约2220相比，首轮提升约6.6%，但TTFT从约3.2s升到约3.9s；60s未带来额外收益。仍差目标约21%，尚未达标。恢复确认轮在正式窗口发生4项Triton JIT，作为冷编译干扰标记，不参与否定暖态候选。现服务cohort30s-selected-001，GPU0-3，idle。444份源码及共享源零漂移。统一K4 q5双lane DBO CPU候选审计待补，未激活，不得直接用于性能测试。

## 当前3000 tok/s目标追加

# Synthetic C64 3000 tok/s 续测

目标为3000 tok/s，目前最佳重复验证约2361 tok/s，仍差约21%。

|配置/轮次|窗口tok/s|含排空tok/s|TTFT ms|TPOT ms|错误|
|---|---:|---:|---:|---:|---:|
| cohort10s-nooffload-001 #1 | 2195.8 | 2232.2 | 3197 | 20.48 | 0 |
| cohort10s-nooffload-001 #2 | 2235.0 | 2252.8 | 2998 | 20.44 | 0 |
| cohort10s-nooffload-001 #3 | 2223.1 | 2256.4 | 3271 | 20.40 | 0 |
| cohort10s-selected-001 #1 | 2227.1 | 2239.2 | 3130 | 20.51 | 0 |
| cohort30s-001 #1 | 2364.9 | 2357.8 | 3849 | 18.70 | 0 |
| cohort30s-001 #2 | 2357.5 | 2378.5 | 3965 | 18.91 | 0 |
| cohort30s-selected-001 #1 | 2290.3 | 2332.3 | 3857 | 19.03 | 0 |
| cohort30s-selected-001 #2 | 2350.0 | 2330.9 | 4087 | 18.70 | 0 |
| cohort60s-001 #1 | 2362.3 | 2249.2 | 4041 | 18.76 | 0 |

30秒cohort两轮均值 2361.2 tok/s，平均TTFT约3.9秒；60秒没有进一步收益。恢复确认轮首批4个Triton kernel在正式窗口JIT，标记为冷编译干扰。

当前配置为30秒cohort、NCCL8、无CPU KV offload、原scheduler。队列空，模型在线。仅GPU0-3，GPU4-7未动。

444份复制源码与共享task4对应源码hash一致。没有完整五档/三类成绩，本文只报告C64子集。运行身份和每轮raw accounting见 records/continued-final-audit.json。
