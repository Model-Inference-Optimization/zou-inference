# DeepSeek V4 Flash 四卡推理优化

本仓库整理 **DeepSeek-V4-Flash-0731** 在四张 RTX PRO 6000 Blackwell 96GB 上的五个推理优化项目。每个项目独立提供源码、配置、中文使用说明、环境记录和原始测量结果。

原项目：[ai4sci-z/zou-inference](https://github.com/ai4sci-z/zou-inference)；组织协作 Fork：[Model-Inference-Optimization/zou-inference](https://github.com/Model-Inference-Optimization/zou-inference)。同事从 **[开始使用.md](开始使用.md)** 进入，包含五项目环境选择、组织 bench 入口和完整复测步骤。

```bash
git clone https://github.com/ai4sci-z/zou-inference.git
cd zou-inference
python3 -I -S -B tools/check_repository.py
```

上述命令仅校验发布文件、五项目清单、原始成绩和 CPU 工具，不安装依赖或启动模型。

| 项目 | 目录 | 代表成绩 | 测量口径 |
| --- | --- | ---: | --- |
| 单流低延迟推理 | [single-stream](single-stream/README.md) | **294.50 tok/s** | 六轮整轮中位数，均值293.81；C1，169输入/512输出，缓存命中0，含TTFT及排空 |
| 长历史高并发推理 | [c128](c128/README.md) | **3,044.50 tok/s** | C128，256请求；131072输入=126976缓存+4096新输入，1024输出；完整排空86.1042秒 |
| Synthetic 吞吐优化 | [synthetic](synthetic/README.md) | **2,361.225 tok/s** | 两轮正式120秒窗口均值；C64，实际4100输入/1024输出，缓存命中0 |
| AgentX 长上下文优化 | [agentx](agentx/README.md) | **1,451.615 tok/s** | C64单档，1200秒正式窗口，2146正式+719非正式请求零失败；完整五档基线另存 |
| Prose 文本推理优化 | [prose](prose/README.md) | **762.34 tok/s** | C64完整请求吞吐，323/323成功；该轮固定窗口与缓存计数不完整 |

这五个数字对应不同的输入长度、缓存、请求内容和时间分母。单流294.50是特定运行状态下的历史高簇，同栈后续复测约275–279；纯decode约302.06是另一口径。Prose另保留可审计的120秒窗口记录542.79 tok/s。各项目README说明完整合同与复测边界。

## 使用顺序

1. 阅读所选项目的中文README，准备对应模型和独立运行环境。单流、C128/Synthetic/AgentX、Prose使用的软件栈不同。
2. 先校验 `SOURCE-MANIFEST.json` 和原始账本，再查看默认dry-run的启动/压测计划。
3. 显式执行才启动服务或提交压测。示例只使用物理GPU0–3；自行部署时确认四卡分配和端口。工具不会停止其他服务。
4. 使用同一输入、缓存和计时合同复测，保留新运行目录和所有失败。

C128提供固定runtime容器配方；Synthetic与AgentX在它的基础上各自保留原始源码路径和校验。Prose采用独立vLLM0.34.0环境与FlashInfer内嵌B12X。新增运行工具已通过CPU与归档检查；容器配方本次未构建，GPU可移植性和性能需在部署机器验证。

三个bench项目使用组织的 **[inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)**，它是需要访问权限的私有仓库；使用方法见其 [docs/quickstart.md](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。本仓库提供提交客户端、固定profile/runner/assets指纹和完整原始结果，不重复发布组织runner及AgentX/Prose资产。同事可使用现有授权服务，或按评测仓库说明准备对应版本，具体见 [开始使用.md](开始使用.md#组织-bench)。

模型权重、虚拟环境本体、编译缓存和凭据不在仓库中。上游版权声明与许可证保留，见 [THIRD_PARTY.md](THIRD_PARTY.md)。
