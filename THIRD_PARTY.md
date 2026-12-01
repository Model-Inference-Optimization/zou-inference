# 上游代码与数据

本仓库包含项目自己的调度、集成和测量代码，以及用于固定历史实验的上游源码摘录和运行证据。上游版权和文件头声明保留；根目录 MIT 许可不改变这些上游组件各自的许可。

- [vLLM](https://github.com/vllm-project/vllm)：Apache-2.0；单流环境0.32.0，C128固定提交 be47189f37f6162991366ff6b91539f6e9d1f432。
- [B12X](https://pypi.org/project/b12x/1.5.1/)：Apache-2.0，固定安装版本1.5.1；许可证副本保存在 licenses/，原始声明保留。
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：Apache-2.0，按各实验记录版本使用。
- [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)：本仓库不包含模型权重，使用者自行取得对应模型与 tokenizer，并遵循模型许可。
- [DeepInfer](https://github.com/deepseek-ai/DeepInfer)：第六项使用上游提交 78f57c13f6425ab99d86fa1d9240c90bc69418dd（Apache-2.0），构建时另行检出；DeepGEMM-sm120 子模块固定 b64107f2b9599ca76445b7f62eedf66bae1d095b。
- DeepSeek-V4.1-Flash-1017：第六项权重不入库，使用者自行取得并遵循模型许可。
- C128固定token语料源自 SWE-bench 风格的公开仓库 issue/patch evidence；生成器和最终token语料的SHA随包保存。原704条输入快照已遗失，尚无法指定其精确公开修订。最终token序列只用于保持该历史压测合同，不替代原数据/仓库许可。

修改依赖版本或换用其他数据时，请重新检查源码校验、数值结果与端到端性能，保留新的运行标识。
