# Inactive FC2 serving loader

`integration.install(worker)` composes after the existing reviewed FC1 schedule installer. It requires a fresh worker before model and graph creation, explicit `TASK4_FC2_METADATA=1`, and `TASK4_FC2_METADATA_GATE` pointing to a complete matching `task4_fc2_metadata/gate_gpu.py` E64 ragged `summary.json` under task4/results. It verifies both frozen source closures; a running, incomplete, E8-only, stale-source or partial-mode gate is rejected. No gate is invented or accepted from the CPU fixture. This loader does not change the frozen candidate or shared b12x installation.

The parser follows the actual gate's `status=passed`, `GPU_used=true`, `source`, `cases`, and `timings` schema. It requires all M16/64/128 × store/atomic × scalar/expert-global combinations; full, analytical constant, ragged/empty/tail, zero input/route, mixed scale and both changed-input graph cases; exact collision for atomic mode; whole output equality, guards, inactive rows, and input immutability. Timings must describe64experts/104ragged source tiles. Timing positivity is a completeness check, not a gain threshold. Promotion still requires the root's separate numerical/performance/model decision.

Factory bindings are replaced by exact original identity across the actual b12x source module, dynamic kernel, packet dynamic kernel and regquant packet dynamic kernel. Supported constructors create the candidate; trellis, N64 repacks/tails and direct routes return the original implementation. The final `_DynamicMoEW4A8Launch` compile entry further admits only H4096/I2048,64local experts, native W4A8 materialized FC2, FP32 route/down/global scales and BF16 output. Other launch dimensions/dtypes restore the original FC2 object before compilation. This is conservative: unsupported shapes retain the existing FC1 wrapper and compiler chain.

The final compiler wrapper is installed by exact identity into both normal and regquant packet implementations plus b12x compiler references. Its explicit `KernelCompileSpec` embeds the incoming key and a digest covering candidate/helper/base closure plus this loader. It then calls the preceding FC1 wrapper, which adds the FC1 key and continues updating its own shape/compile statistics. Status reports factory counts, candidate compilation counts/shapes, unsupported-shape fallback counts, and parent FC1 statistics. A factory count alone does not establish execution.

Use from a new composite extension:

```python
# After the existing FC1 extension/installer and before model loading:
from task4_fc2_serving.integration import install
self._task4_fc2_metadata = install(self)
```

A standalone `task4_fc2_serving.extension.FC2MetadataWorkerExtension` extends the existing FC1 schedule extension. It retains parent initialization/status, installs FC2 afterward, and adds `task4_fc2_metadata_status`. The operator-next composition may call `install` directly after its FC1 setup. No existing extension or task4_operator_next file is edited here. This package is inactive by default and never supports changing an already-captured graph.

Run CPU composition checks:

```sh
python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_serving/verify_cpu.py
```

The CPU checker executes the actual FC1 and FC2 installer code against inert dependency stand-ins, tests factory fallback, exact final compile identities, both cache keys, parent FC1 counter increments, missing explicit-key rejection, stale/incomplete GPU report rejection, loaded-worker rejection, and extension parent-before-FC2/status composition. Its synthetic gate fixtures exist only in memory with explicit CPU labels; no fixture file is written under results. It imports neither torch nor CUDA, does not run GPU compilation or numerical execution, and cannot establish model correctness or speed.
