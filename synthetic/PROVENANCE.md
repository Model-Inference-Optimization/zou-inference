# Synthetic C64 发布审计

2026-11-30，只读服务器文件/已有JSON与本地CPU复算；没有运行GPU、bench、模型请求或服务操作，没有修改服务器。任务仅DeepSeek-V4-Flash-0731，物理GPU0–3；未查询或操作4–7。

## 已确认成绩

原workroot R=`/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127`。当前R中68份可读取Synthetic/C64正式结果逐请求筛选，最高满足实际4100输入/1024输出/cache0的有效单轮仍为cohort30s-001第一轮2364.908333；同配置第二轮2357.541667，均值**2361.225tok/s**。完整8artifact逐一SHA核对通过，不以日报或accounting摘要替代原始复算。

| round | job |120s窗口输出tokens|window tok/s|完整请求输出tokens|完整墙钟s|complete tok/s|正式成功/失败|
|---|---|---:|---:|---:|---:|---:|---:|
|synthetic-c64-01|59da31871239427cae7d4e9e1e49d26c|283789|2364.9083333333|319488|135.503984053|2357.7756937024|312/0|
|synthetic-c64-02|5bde27ca397a469fa666fb9bcd6ea6fb|282905|2357.5416666667|326656|137.339014048|2378.4647229653|319/0|

两轮warmup错误均0，正式共631成功/0失败。window均值2361.225、两轮样本CV约0.2206%。5,000目标未达，不能把单卡/单请求decode或完整请求吞吐拼作5000。第一轮TTFT均值3.8493s/P95 6.6115s、第二轮3.9647s/6.9603s；30秒cohort上限属于服务调度而非延迟免费收益。

Humming-prequant两轮2346.475/2282.725，以及Humming-singlepacket两轮2307.35/2244.233333，均为未晋升负结果。它们的accounting记录在清单内；不能以最新时间或算子微测结果代替最佳正式服务。其它并发档若更高属于不同负载，本项目锁C64；本次未穷尽整账号其它并发档来宣称全局最高。

## 固定测量合同

- synthetic-v1 profile SHA `827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf`。
- runner SHA `6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392`。
- profile原名input_tokens4096，但描述是4096words；必须以实际usage核对：所有正式成功请求均4100输入、1024输出、cached_tokens0。
- concurrency64，modeconcurrency，arrival字段poisson，maxinflight128；warmup30s、duration120s、drain上限120s、cooldown10s，exactOSL、continuoususage、sharedprefix0、thinkingfalse、temperature0、seed42。
- window=`sum(successful measured window_out_tokens)/120`；每token窗口计量随continuoususage保留。complete=`sum(successful measured out_tokens)/(max(start+e2e)-min(start))`，含排空。两者不是互换指标。
- 原8件：result.json、runner.json、requests.jsonl、runner.log、report.html、chart.png、config.toml、benchmark.json。artifact-manifest包含source/storedSHA和redacted标记，清单保留全部。

官方runner**源码未在本账号的已审查非私密目录定位**。runner.json是输出/配置，不是runner源。发布应保留其hash与远程组织bench提交方式；如需离线同口径重跑，必须取得对应SHA的官方runner源，不能临时替换自写客户端后沿用原成绩身份。私密auth文件未读、未收集。

## 服务与完整源码闭包

入口configs/cohort30s-001.json，原启动scripts/launch_baseline.py；TP1/DP4/EP4/PP1，DSparkK4greedy，FP8KV/indexerKV、B12XMoE、DBO、seq32、batched8576、maxmodel327680、GPUutil.88、NCCLSimple8channels、wholedecodegraph160。

scheduler=`cohort_window.scheduler.ExtendedCohortScheduler`；worker=`balanced_k4_packet_20261115.extension.BalancedK4PacketWorkerExtension`。

worker链：balancedK4packet→balancedK4→reusefusion→phaseexecution→executionpipeline→raggedpipeline→structuralcombo→fulltilestreams→packetgraphoverlap。启动runtime/reference_bootstrap另外装nightlyAgRs、B12XEPv2ownershipplanner、fusedroute、sourceFP8AgRs、异步桥、prefillpreload、DBO输入/映射对齐、zeroquery与错误可见性。scheduler链balancedK4→balancedcohort source→wholeprefillsource→phasecoordsource。

运行实现包括FP8packet打包/源量化、strided消费者、BF16RS图内重叠、实际raggedquery metadata、mixedconsensus、fulltileattention、workspacepool/draftcontextreuse、mHCauxfusion、FC1registerepilogue，以及30秒cohort admission。源清单采用明确入口AST传递imports及真实bootstrap启用分支，保留动态核验所需metadata/原始依赖源码，不是只取某个launcher。另含禁用C128分支的import依赖，说明存在不代表启用该优化。

## 版本与pin

当前准确环境：vLLM0.34.0rc1.dev302+gbe47189f3（commitbe47189f37f6162991366ff6b91539f6e9d1f432）、b12x1.5.1、torch2.14.0+cu130（git08187d9e0fba026dc8217405802ab5381dc88d90）、FlashInfer0.7.3、Triton3.8.0、Transformers5.22.2、Tokenizers0.23.3。wheelmetadata/readiness/requirementslock一并列入，无整venv。

`results/cohort30s-001/source-manifest.json`四个cohort文件当前SHA全部匹配。active运行时核验的native/上游pins本次检查全部存在且匹配。部分generation.json里的“parent/newsourceSHA”保留搬迁前历史路径与内容，和当前源码有差异；它们是生成历史，而非worker使用的当前核验，不能把所有generation历史SHA不match误报成活跃环境失效。清单每条保留expected_pin/pin_matches，说明位置。

原sitecustomize有双重源读取替换：将原task4字面路径在加载runtimePython/读JSON时替换为本实验workroot。runtime含硬编码canonical工作根和原task3venv根。**把source文件换目录后直接运行是不成立的。**应像c128已发布方案采用canonical容器mount，在独立容器保留原路径与内容hash；或另做专门可审查重定位适配并重跑资格，不能随意改源后声称原始同hash。CPU归档不能证明新容器GPU可运行。

## 清单交付

`/tmp/synthetic-sota-files.json`目前275条、约8.6MB；每条server_path/publish_path/bytes/sha256/reason。包含：
- source/work下完整明确runtime源闭包、相关sourcepin与gate元数据；原config、launch、bootstrap、审计/提交脚本。
- source/dependency-sources下安装包中被实际核验的源文件（非整venv）。
- 两轮完整原8artifacts及支撑submission/profile/terminal/metrics/accounting。
- runtime/metadata中固定wheel、readiness、requirementslock；负结果摘要。
- optional_evidence单列43MB原始project-gate-summary；实际worker只读compact gate-evidence，不读这个大backlink。保留其路径/hash可额外归档，不强制作为启动依赖。

`/tmp/synthetic-closure-discovery.json`和`/tmp/synthetic-static-closure.json`记录只读源码与推导闭包；不直接作为repo产品文件。`/tmp/synthetic-results-audit-data.json`是原始复算细节，无认证内容。发布前root应统一凭据扫描；明确禁止/runtime/serving和/docs/private-handoff，不收集任何key。

## 发布工具所需工作

原scripts/bench_c64.py硬编码私密auth路径和原tunnel发现；它是历史提交源码，不可要求读者拥有那个文件。对外入口必须显式传benchURL/模型端点/令牌环境或已有组织登录配置，并仅本地使用密钥不写入结果；profile/hash/连续usage/C64合同必须保留。根任务负责新工具与push，本审计没有修改原提交器或仓库。
