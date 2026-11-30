# DeepSeek V4 Flash 0731：四卡单流配置与测量记录

本目录保存 DeepSeek-V4-Flash-0731 在4张 RTX PRO6000 Blackwell96GB 上的单流优化代码、启动参数与原始成绩。优化包括 b12x tiny_decode 的 m≤8 路由、mHC PDL，以及 indexer weights_proj 的 N64→128 零填充。

短代码锚点实际输入169tokens、输出512tokens，C1、服务器前缀缓存命中增量0。历史六轮每轮20个请求，**整轮输出吞吐均值293.81tok/s、中位294.50tok/s，样本CV0.84%**；对应传统 decode 口径约302.06tok/s。这是相同代码运行状态变化后的高簇，后来同栈复核约275–279tok/s。代码与配置可重跑，**不承诺恢复某个进程/分配器状态或293.81分数**。

这里的整轮吞吐包含TTFT和排空，按固定20请求收口，实际每轮约35秒；300秒是请求提交上限。它与组织 Synthetic/C64 的固定120秒窗口是不同负载、不同计时方式。

## 目录与证据

- `source/task1-agent/`：原启动脚本、`patch_n128/`、原 `matrix/` 客户端、配置与语料。保持研究源码内容及SHA。
- `source/dependency-sources/`：安装环境中被核对的依赖源码快照。用于审查/定位，不能代替完整环境安装。
- `source/task1-agent/outputs/bench/sota-baseline-20261103/control/post-screening-20261103-six-round-a/`：六轮原始 `formal-*.json.gz`、逐请求计时、usage、SSE、缓存指标及汇总。
- 历史 `outputs/reports/032-matrix-baseline-preflight/manifest.json` 与 `037-runtime-state-drift/diagnosis.md` 记录版本、源码pin、配置和状态漂移。

不含模型权重、整虚拟环境、编译cache或账号密钥。模型路径指向自行取得的原始 DeepSeek-V4-Flash-0731 权重。

## 已核对的运行环境

| 组件 | 历史安装版本 |
|---|---|
|OS/Python|Linux x86_64，Python3.12.3|
|GPU|4× RTX PRO6000 Blackwell Server Edition，SM120，单卡97887MiB|
|Driver/CUDA|580.173.02 / PyTorch CUDA13.0|
|PyTorch|2.13.0+cu130；git `cf30153c4c131c8164ee7798e5022d810682e2cb`|
|vLLM|0.32.0|
|b12x|1.5.1|
|FlashInfer|flashinfer-python0.7.0.post1|
|Triton|3.7.1|
|Transformers / Tokenizers|5.19.0 /0.23.3|

这是已安装元数据与选定文件的记录，**不是全依赖wheel哈希锁**。manifest中的 `framework_revision` 是源码复合指纹、`model_revision` 是小配置/分词器复合指纹，都不能当上游gitcommit。需要完整二进制复现时，应另行保存环境锁、wheel来源及hash、CUDA工具链和NCCL/cuBLAS版本。mHC `_kernels.py` 只有本次补充的当前pin，没有历史同字节证据。

在独立环境中安装对应版本的基础命令如下；Linux/CUDA13开发工具链和Python开发头文件需已可用。以下命令会创建新环境，不能指向共享实验环境：

```bash
python3.12 -m venv .venv-single-stream
.venv-single-stream/bin/python -m pip install --upgrade pip
.venv-single-stream/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cu130 'torch==2.13.0'
.venv-single-stream/bin/python -m pip install \
  'vllm[b12x]==0.32.0' 'b12x==1.5.1' \
  'flashinfer-python==0.7.0.post1' 'triton==3.7.1' \
  'transformers==5.19.0' 'tokenizers==0.23.3'
.venv-single-stream/bin/python -m pip check
```

版本名称相同不代表源码必然相同。应用补丁前还要核对下节原始hash；来源不同/文件不符应停止并报告差异，不能用行号盲改。若归档了依赖锁，应优先用归档锁重建。

## 精确应用 tiny_decode m8 补丁

仅对新建环境中以下两个文件改动：

```diff
--- b12x/moe/_shared/kernels/tiny_decode.py
+++ b12x/moe/_shared/kernels/tiny_decode.py
@@
-        if m < 1 or m > 4:
-            raise ValueError("tiny_decode supports 1 <= m <= 4")
+        if m < 1 or m > 8:
+            raise ValueError("tiny_decode supports 1 <= m <= 8")
--- b12x/moe/fused_moe/_impl.py
+++ b12x/moe/fused_moe/_impl.py
@@
-        1 <= num_tokens <= 4
+        1 <= num_tokens <= 8
```

原始/补丁后SHA256：

|文件|补丁前|补丁后|
|---|---|---|
|tiny_decode.py|`39893d9c8241136cd92a197358d721448e0a12846cb6c72327c5e663b96df3db`|`d0c67d706e02a5624df3ce7d58abb8d0c6e60ff40ac3acdf84cb12e4fc79e6ea`|
|_impl.py|`fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e`|`dfaa551a00443a3a94dacc3ca6052c48ea718ac50551a1c339c38feb9c579b78`|

历史原始备份位于 `source/task1-agent/archive/{tiny_decode.py.anchor.bak,impl.py.anchor.bak}`。只在源文件匹配补丁前hash时做唯一字符串替换，替换后必须匹配补丁后hash；如果已经匹配补丁后hash则无需再改。不要直接把旧 `_impl.py` 覆盖到另一版 b12x。

补丁工具使用标准库，元数据探针以 `-I -S` 跳过启动hook；先预检两个文件再写入，并拒绝共享历史虚拟环境路径。先核对，再应用：

```bash
python3 -I -S -B tools/apply_m8_patch.py --python "$PWD/.venv-single-stream/bin/python" --check
python3 -I -S -B tools/apply_m8_patch.py --python "$PWD/.venv-single-stream/bin/python"
```

若两文件已经匹配补丁后hash，工具报告 `already_patched`；任一文件不符则在写入前停止。也可显式传独立新venv的 `--site-packages`。不要指向共享历史环境。

这三行是实际优化修改。文件头说明是否同步属于上游维护事项；本包保持当时测量源码hash。m≤8不会自动证明所有形状/模型质量，通过本节只表示源码变换正确。

## 参数化启动

历史脚本 `source/task1-agent/scripts/start-b12x-n128pad.sh` 写死原账号路径、GPU4–7、端口8001和日志路径，作为证据保留。当前分配仅GPU0、1、2、3，**不要直接运行历史脚本**。

发布工具将历史研究源码保留为只读输入。`launch.py` 默认只打印命令、白名单环境、文件hash与identity，不查询GPU、不写运行目录、不启动服务；只有 `--execute` 才启动。它固定只允许物理GPU0–3，执行前检查这四卡是否有compute进程及指定端口是否可绑定，有占用就退出，不停止任何服务。运行目录必须不存在。

先校验归档（只读CPU）：

```bash
python3 -I -S -B tools/verify_archive.py --bundle-root "$PWD"
```

然后预览启动计划，再在独占GPU0–3且端口空闲时显式启动：

```bash
export PROJECT_ROOT="$PWD"
export MODEL='/absolute/path/to/DeepSeek-V4-Flash-0731'
export RUN_DIR="$PROJECT_ROOT/runs/single-stream-$(date -u +%Y%m%dT%H%M%SZ)"
export PORT=8012
export VENV_PYTHON="$PROJECT_ROOT/.venv-single-stream/bin/python"

python3 -I -S -B tools/launch.py \
  --bundle-root "$PROJECT_ROOT" --model "$MODEL" --python "$VENV_PYTHON" \
  --gpus 0,1,2,3 --port "$PORT" --run-dir "$RUN_DIR"

python3 -I -S -B tools/launch.py \
  --bundle-root "$PROJECT_ROOT" --model "$MODEL" --python "$VENV_PYTHON" \
  --gpus 0,1,2,3 --port "$PORT" --run-dir "$RUN_DIR" --execute
```

执行后在新目录保存 `identity.json`、`launch-receipt.json`、`service.log` 与profiles目录。启动工具读取当前四个小模型文件（config、generation_config和两个tokenizer文件）与明确依赖源码、版本，逐项与归档目标pin比对，差异直接停止。identity只证明启动计划与文件状态；进程启动回执不等于服务就绪、实际权重身份、正确性或性能验收。须等待日志完成模型加载与graphcapture，并独立确认新端点提供目标模型后，才进行压测。

实际配置为TP4、**没有EP**、DSparkK5；旧脚本陈旧注释中的K3与131072不是实际参数。historical graph cap1536同时覆盖短prompt prefill；不能只按verify六tokens把图上限缩到48/96。`B12X_MHC_PDL=1`与N128hook应在服务启动前设置。

历史manifest记录max_num_batched_tokens8192；max_num_seqs1024是当时源码默认推断，并未RPC直接核验。此处没有凭空增加新flag；新环境应核对实际解析结果并保存argv、白名单环境、源码hash及启动日志，避免默认值变化。

新节点若需要额外编译include路径，只添加该节点实际安装的Python/CUDA开发头文件；不要复制原账号的 `$HOME/.local/pydev` 路径。`PYTHONPATH`必须是包中已pin的hook目录，不能叠加其它实验hook。

## 使用原 matrix runner 重测短代码锚点

原runner的准确CLI为 `--config`、`--out` 与互斥的 `--plan/--run/--report`；`report_campaign.py`以结果目录为位置参数，并要求 `--out-report`。下面不会改研究源码，只生成新的配置与结果。

### 生成新配置

`prepare_benchmark.py`读取本次launch生成的identity，复制归档高簇config到新的 `RUN_DIR/anchor.json`；只更新端口、模型/语料路径、GPU监控名单和本次文件指纹，保持原轴与测量契约。不会改归档config，已有输出文件则退出。

```bash
python3 -I -S -B tools/prepare_benchmark.py \
  --bundle-root "$PROJECT_ROOT" --run-dir "$RUN_DIR" --model "$MODEL" \
  --gpus 0,1,2,3 --port "$PORT" --plan
```

`--plan`会调用原matrix runner生成一个169/512/C1/code/cold测点计划，不访问服务/分词器。此步骤本身不发压测请求。

原 `snapshot_sota.py` 包含历史GPU4–7和目录假设，新配置不使用旧verified_manifest验证新进程。工具记录当前dependencyhash、model小文件hash、完整argv与白名单环境；原runner的 `run.json` 会把fingerprint来源写成 `operator_supplied_not_server_verified`。这不是活跃进程的RPC核验，不应改称“已核验服务”。

### 先计划，再正式运行，再复算

```bash
.venv-single-stream/bin/python source/task1-agent/matrix/matrix_run.py \
  --config "$RUN_DIR/anchor.json" --out "$RUN_DIR/anchor" --plan

.venv-single-stream/bin/python source/task1-agent/matrix/matrix_run.py \
  --config "$RUN_DIR/anchor.json" --out "$RUN_DIR/anchor" --run

.venv-single-stream/bin/python source/task1-agent/matrix/report_campaign.py \
  "$RUN_DIR/anchor" --out-report "$RUN_DIR/anchor-report"
```

`--plan`只生成计划，不访问服务或分词器。该配置只有一个case，即短代码锚点；无需 `--only`。`--run`会访问服务并实际发送请求。重复命令只续跑未完成轮次；失败/证据不足默认保留，不自动抹掉。追加测量需显式 `--run --only <case_id> --additional-rounds N`，并保留原结果身份。

本配置保持：169实际输入、512实际输出、temperature0，C1 closed-loop，1轮4秒warmup，正式6轮，每轮20请求，300秒提交上限，timeout180秒，cache_salt_supported=true、cold、quiet3秒、原语料与原payload。`legacy_anchor_payload=true`按历史请求删除cache_salt/top_p字段；零命中由服务指标增量核验，不能只看请求字段猜测。

运行后检查所有请求usage确为169/512、max_inflight1、0失败、prefix hit delta0、raw计时与汇总一致。保留整个case目录、失败轮、inputs.json、监控与原始SSE。不要只留下吞吐摘要，也不要用不同语料替换这个锚点后继续沿用同一个成绩标签。

## 算分与已有结果

整轮输出吞吐：

```text
sum(successful completion_tokens) / raw.wall_duration_s
```

墙钟包括首请求下发后的prefill/TTFT、所有decode、客户端与排空。它不加input tokens，不减TTFT。历史每轮10240输出，六轮复算：

|轮|墙钟秒|整轮tok/s|TTFT均值ms|
|---:|---:|---:|---:|
|1|34.798721431|294.263684955|50.724|
|2|34.489036223|296.905948134|50.398|
|3|35.021256739|292.393847437|50.457|
|4|34.743663036|294.730005567|50.172|
|5|34.727738927|294.865151501|50.058|
|6|35.348093866|289.690302363|50.590|

六轮均值293.8081566595、中位294.4968452607、样本CV0.8437567880%。不是“293.8纯decode”。

历史 legacy decode 的计算为每请求 `TPOT=(t_end-t_first)/(N-1)`，轮内取TPOT均值，跨轮再取均值，最后取倒数，约302.0621tok/s。另有以`t_last`结束的conventional decode指标。SSE一次可输出多个tokens，历史没有精确first_chunk_tokens，因此这些decode值是传统近似，不是精确设备计时。TTFT和整轮输出/墙钟仍有完整原始证据。

旧日报279.4/286.9来自另一组旧perf数据的整轮中位数/TPOT倒数，和本六轮状态不同。另有256/目标8192冷输出306.88单轮及可预测w3中位316.45，语料、输出长度、复测证据不同，不并入本锚点。

## 适用范围

18项历史依赖源码pin及原matrix4个核心文件本次核对均未漂移；这支持代码归档，不等价于在当前GPU/完整环境重新验收。质量正确性需要独立数值或任务检查，接受率相近不能替代正确性验证。

本包追求可追溯的源码、配置、原始记录和明确计时。后续优化应在同一负载上重复测量，并把运行状态变化、环境升级和代码收益分别记录。
