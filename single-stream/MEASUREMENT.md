# DeepSeek-V4-Flash-0731 单流原始成绩与源码审计

2026-11-30；只读服务器与本地文档/CPU计算。未初始化GPU、未发模型请求、未运行bench、未启停服务、未改服务器文件、未推GitHub。所有判断限于本次查到的留存工件，不宣称穷尽账号全部历史或世界纪录。

账号项目根 `/home/zoujiarui/aiinfra`；本报告简称 R=`/home/zoujiarui/aiinfra/task1-agent`。
机器可读交付：**`/tmp/single-stream-sota-files.json`**（30代码/依赖条目、26证据条目，绝对路径、建议打包路径、大小、SHA256；含6轮原始复算和历史配置）。

## 先说结论

1. **不能简单断言“约286一定不含prefill”。** 老报告中279.4/286.9确实分别是整轮墙钟/legacy decode，但这不是全部历史：找到同169输入/512输出、C1、cache0的**6轮整轮吞吐均值293.8082 tok/s、中位294.4968**，其中每轮289.69–296.91，明确包含TTFT和排空。
2. 这6轮是11月3日相同服务/相同源码的**运行状态漂移高簇**，已有文档主动记录原因未归因；不是某个新增补丁的因果提升，也不能保证一重启就复现293.8。11月4–9普通状态又在约275–279。准确可公开表述：**“历史六轮短代码锚点整轮均值293.81；同栈常态复核约275–279，存在运行状态漂移。”**
3. **293.8也不是现有Synthetic/C64的固定120秒窗口口径。** 该历史C1按每轮20请求收口，300秒仅上限；实际墙钟34.49–35.35秒。吞吐=成功输出总tokens/首轮请求开始至最后排空完成墙钟。包含prefill，但不是固定窗口稳态吞吐。
4. 同账号还有其它更高但不可混榜的单流：冷256输入/目标8192输出单轮306.8777整轮tok/s（实际7865–8192输出；16成功；cache0），以及可预测w3的3轮CSV中位316.45/单轮327.18（内容、实际输入及原始逐请求证据不同）。**单流SOTA必须绑定负载与统计，不能只拿最高数。**
5. 现存n128pad源码可明确定位；18项历史framework源码pin全部仍匹配，原matrix四核心runner SHA也全部匹配。可以打包历史代码与证据，但还不能称完整可保证293.8的环境复现：缺完整wheel/build锁、部分PDL内核没历史pin，硬件/分配器/进程状态无法由源码还原。

## 三类历史单流不要混淆

| 记录 | 输入/输出/内容 | cache | 统计 | 包含TTFT的整轮tok/s | legacy decode |
|---|---|---:|---|---:|---:|
|旧n128pad_k5|真实代码prompt169 /512；旧CSV名义input_len写1024|报告记0|6×20请求，旧CSV|中位279.44；均值278.5883|由已四舍五入TPOT中位3.485ms得约286.94；报告写286.9|
|原matrix初始anchor|169 /512 code|0|6×20原始请求|均值277.3692；中位277.4315|284.7775（轮均TPOT再取均值倒数）|
|11月3日post-screening高簇|169 /512同一code锚点|0|**6×20原始请求，原始复算**|**均值293.8082；中位294.4968；样本CV0.8438%**|**302.0621**|
|11月4日anchor_measure|169 /512同code|0|5轮matrix汇总|中位278.9638|286.9306|
|11月5日guard|169 /512同code|0|3×20matrix汇总|中位275.8221|284.4017|
|11月9日single_w1_post|旧perf代码负载；CSV名义input_len1024|该CSV本身无命中字段|3×20旧CSV|中位278.18；均值278.8467|四舍五入TPOT中位3.50ms，约285.71|
|11月7日冷长输出测点|256 /目标8192 code；实际7865–8192|0|单轮16请求，实际426.05秒|306.8777|307.6350|
|11月9日single_w3_post|可预测JSON内容；实际输入需另证|旧CSV不记录命中|3×20旧CSV|中位316.45；均值317.6267；单轮327.18|与code不可直接比较|

这里“cold”指本轮服务器前缀缓存指标增量命中0，**不是冷启动模型/编译器/CPUcache/GPUcache**。prompt是热服务上的真实短代码题，不应该写成“热前缀缓存成绩”。

原始主证据目录：
`R/outputs/bench/sota-baseline-20261103/control/post-screening-20261103-six-round-a/`
case id：`a0bd535d6ee295c2a2f406bd`。

## 六轮逐条复算，明确计入prefill

每轮20个成功、0失败，每条usage实际169输入和512输出，因此每轮输出10240、输入3380。cache.hit_ratio=0、verified=true、server prefix_hits增量0。所有请求max_inflight=1。每轮的raw.started_monotonic与raw.ended_monotonic覆盖整轮墙钟，summary.output_tps和原始输出/墙钟在1e-10内一致。

| 轮 | 墙钟s | 输出tokens | 复算整轮tok/s | TTFT均值ms | legacy decode tok/s |
|---:|---:|---:|---:|---:|---:|
|1|34.798721431|10240|294.263684955|50.7241|302.622316214|
|2|34.489036223|10240|296.905948134|50.3977|305.353039117|
|3|35.021256739|10240|292.393847437|50.4575|300.595376539|
|4|34.743663036|10240|294.730005567|50.1720|303.013910179|
|5|34.727738927|10240|294.865151501|50.0575|303.147844379|
|6|35.348093866|10240|289.690302363|50.5900|297.753002750|

6轮output_tps算术均值293.8081566594797、中位294.4968452607357、样本CV0.8437567880372202%。合计120成功请求，输入20280、输出61440。

原始文件均为`.../cases/a0bd535d6ee295c2a2f406bd/formal-NNN-<attempt>.json.gz`，完整文件名和SHA在json交付中。warmup也保留但不计正式分数。

**停止条件原文**：`mode=fixed_requests,target_requests=20,max_admission_duration_s=300,request_timeout_s=180`。首轮实际admission33.290895072s、drain1.507826359s、总34.798721431s，termination=`target_requests_admitted`、full_admission_interval=false。因此不能写成“300秒窗口294”，更不能写成现有120秒官测成绩。

### 公式与源码精确位置

- `R/matrix/matrix_client.py:611-637`：只汇总success请求；output=sum(completion_tokens)，wall=raw.wall_duration_s，output_tps=output/wall。**没有减TTFT或输入tokens**。输出/输入两种吞吐另列，不能用input_output_tps冒充输出吞吐。
- `R/matrix/report_campaign.py:138-152`：直接从raw重新算output/wall并与reported值比对；legacy每请求TPOT=`1000*(t_end-t_first)/(N-1)`；`:180-181`取轮内TPOT均值倒数。
- `report_campaign.py:205-222`：再对轮均TPOT取均值倒数得到302.0621。不是直接把每请求/每轮decode速度算术平均。
- 客户端另有conventional `(N-1)/(t_last-t_first)`，见`matrix_client.py:221-222`；legacy用t_end而非t_last，含响应结尾小尾巴。
- 原始SSE每chunk通常携带多个tokens；这6轮`first_chunk_exact_requests=0`、first_chunk_tokens=None，故**纯decode是首输出到末输出的传统近似口径，不是精确设备token时间**。exact decode没有足够服务端逐chunkusage，不能伪称“精确decode302”。
- 旧`R/scripts/perf.py:473-475`TPOT=(e2e-ttft)/(tokens-1)，`:578`输出吞吐=out_tokens/duration，`:586`TPOT先四舍五入到2小数，CSV中的“286.9”可能再由倒数产生，无法从CSV恢复未四舍五入每请求值。

## 高簇的来源和复跑风险

`R/outputs/reports/037-runtime-state-drift/diagnosis.md:3`明确记载：同配置、未重启，从277.3692升到293.8082（+5.9267%），并非新优化。`035-candidate-screening/SCREENING.md:40`记录服务PID/source/launch未变、CV0.8438%，不能记为A或Tree收益。`040-restart-drift-isolation.md`又记11月5日同栈275.8，含一次误用final启动脚本后被SOTA guard挡住、再改回n128pad的更正。

这解释为什么11月9总结继续报279.4，而历史原始数据确实有更高的含TTFT测点。不能因此抹去高簇，也不能把高簇变成未证实可重现的补丁宣传。适合包内同时保留初始anchor与高簇、说明实际运行状态影响。

## 精确软件栈与启动链

历史manifest：`R/outputs/reports/032-matrix-baseline-preflight/manifest.json`，captured_at2026-11-03T11:40:54Z。

- vLLM0.32.0，b12x1.5.1，flashinfer-python0.7.0.post1；PyTorch2.13.0+cu130，torch CUDA13.0，torch git cf30153c4c131c8164ee7798e5022d810682e2cb。
- transformers5.19.0、triton3.7.1、tokenizers0.23.3；driver580.173.02、RTX PRO6000 Blackwell Server Edition。
- **TP4，无EP**；b12x MoE；DSparkK5；FP8KV与FP8indexerKV；禁止flashinfer autotune；CUDAgraph cap1536；maxmodel163840；GPUse0.9；实际maxbatched8192。
- `max_num_seqs=1024`是历史manifest从源码/device推断，原服务无RPC，不能写成已直接RPC核验。
- 原权重仍`models/DeepSeek-V4-Flash-0731`，本审计未读取或hash权重分片。manifest的model_revision是小配置/分词器组合hash，**不是已证实HFgitcommit**；framework_revision也是选定文件复合hash，不能当vLLMgitcommit。
- 活跃增量：tiny_decode m上限4→8、B12X_MHC_PDL=1、indexer weights_proj N64→128零填充。

**启动脚本**`R/scripts/start-b12x-n128pad.sh`当前SHA：
`a581207f661feff6bd6c0b3e3957cd0f62fd220027a13d2408ceb68053a74f1d`。
当前脚本注释含旧K3/maxlen131072等陈旧说明；应以实际argv K5/maxlen163840为准。脚本里`CUDA_VISIBLE_DEVICES=4,5,6,7`是历史分配，**当前只授权0123，绝不能直接运行这个脚本**。root上传前可保留为history，另写默认0123、只print或显式optin的新启动入口；不得悄悄覆盖历史脚本后再称原样复现。还应避免覆盖当前8001或现有服务日志。

**N128hook**`R/patch_n128/sitecustomize.py`SHA：
`a9f82a3b7337948572292697deedc1b361e7a1934c854dc260bfed47d2e62932`。
保留原ReplicatedLinear/权重加载，在firstforward懒建零填充权重、F.linear再切回原64输出。没有模型权重文件改动。它是针对旧vLLM模块接口的hook；不能假定直接用于当前nightly。

**tiny m8精确差分**：以R/archive的原始备份对照当前安装文件：
- `archive/tiny_decode.py.anchor.bak`→`.venv/.../b12x/moe/_shared/kernels/tiny_decode.py`仅两行改动：m>4改m>8、报错文字4改8，实际位置93–94。
- `archive/impl.py.anchor.bak`→`.venv/.../b12x/moe/fused_moe/_impl.py`仅一行num_tokens<=4改<=8，当前12323。
- 当前tiny SHA`d0c67d706e02a5624df3ce7d58abb8d0c6e60ff40ac3acdf84cb12e4fc79e6ea`；impl SHA`dfaa551a00443a3a94dacc3ca6052c48ea718ac50551a1c339c38feb9c579b78`。
- mHC开关真正定义在`b12x/norm/mhc/_kernels.py:158`；本次补pin`91a574e16dcdc978716f87f5deb49d2682442258653b4f8fefcf1236a4dccc06`。这个文件不在当时manifest，故标注**current-only pin**，不能冒充历史同字节证明。

18项历史framework source pin包括tiny/impl、mhc preparation/tuning、旧vLLM dspark/model/attention/compressor/quant/cache/scheduler/argutils/torchversion和activehook，**当前逐文件全部MATCH**。这来自manifest指定的绝对路径读取，没有扫描或复制整虚拟环境。

matrix原4核心runner current SHA也全match运行记录：matrix_run=e40a659…、matrix_client=aa02d9…、matrix_monitor=8330c3…、prepare_corpora=96c011…；v2的matrix_run已不同，不能用v2脚本冒充原runner。anchor.jsonl当前SHA仍`89b1acd023a6ea9cdebc636d94aea440f27f3b188361ea19866129429f56448e`。

## 可打包清单与边界

机器清单`/tmp/single-stream-sota-files.json`给每个文件的绝对source和建议bundle路径。root可直接服务器打包选定文件；本审计没有上传。

最小实用包：
1. `scripts/start-b12x-n128pad.sh`历史启动证据、`patch_n128/sitecustomize.py`；原tiny/impl备份与当前两个源码（或由二者生成的精确patch）。
2. `matrix/{matrix_run,matrix_client,matrix_monitor,prepare_corpora,report_campaign}.py`、原测点config.json、anchor.jsonl、inputs.json；保留原hash。旧`perf.py`作为279.4/286.9来源另存，不与matrix原始口径混用。
3. 高簇6份formal rawjson.gz+run.json+summary.csv+round_evidence.csv+plan.jsonl+drift-review.json；初始anchor的summary/run、历史manifest；最好连初始6份raw一并带上（目前json清单主正式原始为高簇6份，初始raw路径已知可补）。
4. `037-runtime-state-drift/diagnosis.md`、`035.../SCREENING.md`、`040-restart...md`、`023-longrun-log.md`，以原始数据优先。
5. 上述历史manifest列出的依赖源码作sourcepin/可审查补丁参考；完整环境应从明确版本的合法上游包恢复。**不打包整.venv、任何凭据、Git私钥、模型权重、GPU/编译cache。**保留原项目license及上游license要求。
6. 包内新说明应将“replayable code/config”与“未保证重现293.8运行状态”分清；不能把本次只读检查写成真实重跑验收。

## 未解决项

- 账号是否另有更新“286整轮”独立项目：本次查task1-agent全部36份summary.csv/158个C1汇总行和task1旧runs.csv424行、相关docs，没有发现可替代上述匹配锚点的286整轮复测簇；不据此宣称全局不存在。task3/task4/6/7主要是组织bench高并发，不把日志里generation286当C1成绩。
- 旧perf只保留聚合CSV；其当前源码不持久化逐请求响应，因此279.4/286.9的未四舍五入decode无法在这批留存中精确恢复，不能把报告小数当原始精度。
- 6轮高簇exactfirstchunktokens未提供，传统decode是近似。整轮输出/墙钟仍可精确复算。
- 完整wheel/编译器/NCCL/cuBLAS版本锁和历史mHC_kernels hash不足；本次仅核验选定源码。
- 模型权重revision没实读；从modelname和小文件pin证明模型配置，不能当完整权重内容证明。
- 无当前GPU上的重跑或质量测试；旧报告用接受率相近声称“数值正确”不构成独立正确性验证。上传代码时保留测量事实，勿拔高成质量验收。
