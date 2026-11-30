# Prose 当前版本来源

当前记录来自 task7 的 `results/prose-c64-20261130/tp4-ep4-k2-simple16/`。原始启动脚本、TP4/EP4适配、warmup与调度器分别逐字节归档；13项被bootstrap校验的原生源码也随仓库保存。详细路径与SHA256见 `SOURCE-MANIFEST.json`，逐文件来源见 `provenance.json`。

测量：101552/120=846.2666666667 tok/s；完整批次115591/133.997909761=862.6328590212 tok/s。正式390/390成功；非正式68中1条doc_qa request_timeout。缓存3580160/4704452=76.10153106%。所有失败和quality-target不一致原件保留，未称整轮零失败或完整质量认证。

公开启动入口 `tools/serve_best.py` 由原run-tp4ep.py配置生成，仅把专属runtime/目录/四卡/端口/认证改为使用者提供，并在新run目录重定位bootstrap的RUNTIME常量。原始源码不回写。原生source pins仍强制校验。

软件：Python3.12、vLLM0.34.0、PyTorch2.14.0+cu130、FlashInfer0.7.3、Triton3.8.0；依赖freeze在environment/requirements.txt。shim和workspace128→512MiB补丁保留原字节。模型权重、共享虚拟环境、编译缓存、认证文件未发布。本次上传没有启动服务或进行压测；公共入口的GPU可移植性与性能仍待目标机复测。
