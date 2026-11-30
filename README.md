# DeepSeek V4 Flash 四卡推理优化

DeepSeek-V4-Flash-0731 在 **4 × RTX PRO 6000 Blackwell 96GB** 上的推理优化。包含单流、高并发和 Synthetic、Prose、AgentX 三种负载的源码、运行配置与实测结果。

| 编号 | 项目 | 代表成绩 | 测量设置 |
|---|---|---:|---|
| 1 | [单流推理](1-单流推理/README.md) | **294.50 tok/s** | C1，169 输入 / 512 输出，六轮中位数，含 TTFT |
| 2 | [高并发推理](2-高并发推理/README.md) | **3,044.50 tok/s** | C128，131072 输入，其中 126976 缓存 / 4096 新输入，1024 输出 |
| 3 | [Synthetic 吞吐优化](3-Synthetic吞吐优化/README.md) | **2,361.225 tok/s** | C64，实际 4100 输入 / 1024 输出，缓存命中 0，120 秒窗口两轮均值 |
| 4 | [Prose 文本推理](4-Prose文本推理/README.md) | **762.34 tok/s** | C64，多轮文本，完整请求吞吐，323 / 323 请求成功 |
| 5 | [AgentX 长上下文推理](5-AgentX长上下文推理/README.md) | **1,577.499 tok/s** | C64，1200 秒窗口，2284 / 2287 请求成功 |

各行的输入、缓存和计时方式不同，详细参数见项目 README。单流整轮均值为 293.81 tok/s，纯 decode 约 302.06 tok/s；Prose 的固定窗口对照为 542.79 tok/s。

## 使用

```bash
git clone https://github.com/ai4sci-z/zou-inference.git
cd zou-inference
python3 -I -S -B tools/check_repository.py
```

从 **[开始使用.md](开始使用.md)** 选择项目，按对应 README 安装环境、准备模型、启动服务和运行压测。文件检查和原始结果复算可以直接在 CPU 上运行，具体见 [测试说明.md](测试说明.md)。

单流使用独立 vLLM 0.32.0 环境，Prose 使用独立 vLLM 0.34.0 环境；高并发、Synthetic、AgentX 使用固定 nightly runtime。后两者的基础镜像由 `2-高并发推理/` 提供。AgentX 默认启动 1577 配置，包括 native PV、K5 和文件 KV 查询实现。

## 评测

Synthetic、Prose、AgentX 使用组织私有仓库 **[Model-Inference-Optimization/inferoptim-bench](https://github.com/Model-Inference-Optimization/inferoptim-bench)**，使用方法见其 [docs/quickstart.md](https://github.com/Model-Inference-Optimization/inferoptim-bench/blob/master/docs/quickstart.md)。同事需要该仓库或现有 bench 服务的访问权限。本仓库提供相应客户端与结果，不重复打包组织 bench。

原仓库：[ai4sci-z/zou-inference](https://github.com/ai4sci-z/zou-inference)；组织 Fork：[Model-Inference-Optimization/zou-inference](https://github.com/Model-Inference-Optimization/zou-inference)。

模型权重、虚拟环境、编译缓存和凭据由使用者自行准备。上游代码许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。
