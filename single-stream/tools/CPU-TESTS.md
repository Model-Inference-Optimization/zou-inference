# 发布工具 CPU 验证

2026-11-30。未初始化 GPU、未运行模型/服务/bench、未改服务器。

本地临时目录中创建独立无 pip venv、distribution metadata、真实归档tiny_decode/_impl原件以及小模型fixture。12项检查通过：

1. 补丁预检不写目标。
2. 第二文件hash不符时第一文件不变。
3. 两真实原件应用后三行变换后hash精确匹配历史目标。
4. 重复应用为already_patched。
5. 拒绝共享历史环境路径。
6. 真实启动工具dry-run不写运行目录、不查GPU、不启动服务，argv为显式venv python→同环境vllm console→serve。
7. 元数据子进程-I -S，外部sitecustomize不执行。
8. GPU4–7及不完整/重复卡号列表均拒绝。
9. 模拟execute前置检查仅生成--id=0,1,2,3的nvidia-smi查询；没有实际GPU命令。
10. 根据fixture launch identity生成新anchor配置，并调用真实归档matrix runner --plan通过，不访问服务或分词器。
11. 已存在anchor配置不会覆盖。
12. 工具可在-I -S -B下运行；外部PYTHONPATH注入的sitecustomize不执行。

检查脚本 `/tmp/test_single_stream_publish_tools.py`，结果 `/tmp/single-stream-tools-test-results.json`；目录为交付工具，原始研究源码未改。

verify_archive的hash与原始计时复算测试另见其独立测试记录。

## 真实六轮原始结果集成验证

在只读SSH取出六份既有gzip结果后，于本地临时bundle建立SOURCE-MANIFEST并运行 `verify_archive.py`（未发送请求或运行GPU）。返回pass：120成功/0失败，output均值293.8081566594797、中位294.4968452607357、sampleCV0.8437567880372202%，TTFT均值50.39978060134066ms、legacydecode302.06209789944035。原始usage169/512、C1无重叠、指标增量cache0和raw墙钟全部核对。

结果 `/tmp/single-stream-verify-real-results.json`；只读原始工件未改。发布的完整bundle仍须对其全部manifest文件再跑一次同工具（本次真实集成bundle只列六raw）。
