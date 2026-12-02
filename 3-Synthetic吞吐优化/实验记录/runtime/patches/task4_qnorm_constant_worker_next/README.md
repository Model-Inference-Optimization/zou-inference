# Constant-N Qnorm fresh-worker qualification

Inactive entry uses retained OperatorWorkerExtension then task4_qnorm_inplace_next integration exactly once. Explicit TASK4_QNORM_CONSTANT_N=1 required. No FC2 coverage/router change included. Existing current and future source locks are unchanged.

gate.py defaults to a stdlib-only plan; --execute explicitly imports CUDA and must only run after no official benchmark or service occupies GPU4. Isolated Triton cache tests variable rows produce one Qnorm specialization, plus native numerical/KV/stream/graph/allocation gates. GPU execution, timing, full-model smoke/long-history stability and formal acceptance remain pending. Zero-row native support is probed explicitly and is not assumed.
