# Performance cache wrapper

`wrapper.apply_cache(basecfg, basepins)`在实际packet/整合性能候选之外添加原共享
缓存、β4路由、RemainingReadyKV调度。**不定义worker、不调用模型init、不改
workerID、不重新安装native固定数学路径**。8个小Python文件，无额外测试框架。

原native-cache-v1保持不变。modules.py/startup.py/external-sources.json/
prior-cache-config.json与其逐字节一致。25个原CPU模块按原绝对路径/SHA复用，
没有旧runtime/sitecustomize/reference_bootstrap/TASK3环境，原缓存逻辑不改。
primary96GiB/rank+private384GiBtmpfs/364GiBdata/16GiBfloor原owner预算不变。

basecfg先由实际候选已审核builder生成**新runID**。basepins须包含实际child
manifest、完整transitive sources/receipt锁和自己的config_compat入口：

```json
{
  "package":"/absolute/reviewed/base/package",
  "manifest_sha256":"exact SHA",
  "manifest_env":"TASK4_ACTUAL_CHILD_SHA256",
  "worker":"actual.worker.ExactWorker",
  "entry":"/absolute/reviewed/base/package/entry.py",
  "compat":"/absolute/reviewed/base/package/config_compat.py",
  "compat_sha256":"exact SHA",
  "source_pins":{"/absolute/source-or-actual-receipt":"sha256"}
}
```

实际运行entry按此descriptor验证manifest全部files、真实env值、transitive pins，
再加载**该实际compat.install()**（如packetV4仅准许PacketDBOWorker），然后原
CPUmodulefinder/router/CLI。不得把nativeV5compat冒充整合worker兼容入口。
初始最小支持已读过的packetV4，descriptor helper `packet_pins(source_pins)`
固定其manifest aad3e5...、worker PacketDBOWorker和compat a66d3...。完整
source_pins由root实际packetdbo.contracts.verify(...)取得，再加实际五个gate
receipt SHA；它的包本身未完成模型gate，wrapper不授予任何通过资格。

```python
# Root在实际候选path/source锁齐全时使用；不加载GPU。
from wrapper import packet_pins, apply_cache
pins=packet_pins(actual_packet_source_locks_and_receipt_hashes)
wrapped=apply_cache(actual_packetV4_basecfg,pins)
```

通用文件接口（只写新config）:

```bash
PY=/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python
C=/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-performance-cache-v1
"$PY" -I -B "$C/wrapper.py" --base-config ACTUAL-BASE.json \
 --basepins ACTUAL-BASEPINS.json --output ACTUAL-WRAPPED.json
```

原scheduler需要迭代统计，使用旧1632的profiler配置capture=false，无自动采样。
新wrapped完整config准备好后，root在formal结束/旧owned服务退出之后，按原
preflight/mount/prepare_owner流程提供新run私有384GiBmount。wrapper不挂载、
不停止、不删文件、不借用oldowner。generic原clean0123launcher复用：

```bash
"$PY" -I -B "$C/launch.py" --config ACTUAL-WRAPPED.json \
 --base-config ACTUAL-BASE.json --basepins ACTUAL-BASEPINS.json --run
```

实际owner configSHA/384GiBmount/364GiBcap先只读验证，所有base+cache+receipt
source锁进入launchmanifest，原GPU0123empty、port、uid/newgeneration/Popen规则
保留。默认wrapper/launch不作任何GPU/network/mount/process操作。

模型质量：沿实际child原controller、原target fullvocab比较、post36/1024及
缓存控制执行；只将service identity绑定新config，不改阈值或放松实际激活。
共享缓存继续**原样**`W/cache-candidates/replay_shared_fs.py --service-dir D
--output D/sharedfs-performance-01 --expect-cross-rank --run`，16请求原body、
4rank实际nativewrite/read/cachehit、full32tokens跨rank/coldsalt相等、原SSE与
失败保存。primaryCPU-only restore仍不可用TP4脚本假代DP4，容量/identity适配
缺口与前版一致。正式原C64/1200s/runner/profile均不改。

CPU检查6项通过：packet和未来整合actualworker身份保留；baseconfig不变；
wrongworker/manifest/legacyenv拒绝；manifest/compat/source篡改拒绝；原CPU
资源字节相同；真实packet兼容源worker限定核对；default-I-B无动作。
无GPU模型或跑分通过声明。其他整合包descriptor由其作者/root提供实际SHA。
