# CPU verification

- Pinned original configuration SHA verified against read-only server copy.
- Dry-run makes no subprocess/GPU call; only deployment listener/profile/cache/IPC/headers/PATH differ. All performance argv and tuning environment unchanged.
- CPU tests confirmed unsafe run IDs, modified config and execution outside canonical container are refused. Fresh result/cache/IPC path checks are implemented but were not executed inside a container.
- Remote client dry-run makes no network call or credential read.
- Mock remote run downloads eight artifacts, redacts credential fields and known token strings, preserves untouched raw bytes and records original/stored hashes.
- Active job detection covers official spec.url; POST is attempted once only after durable intent. Mock transport failure retains intent and does not resubmit.
- py_compile passed for both Python tools.

No image build, GPU request, model execution, service launch or real bench submission was performed. Container portability remains unverified.

2026-11-30：新增标准库host/cgroup/shm/disk容量守卫，14组CPU fixture通过，覆盖父cgroup更严格、v1/v2祖先、namespace root、16GiB shm拒绝384GiB KV、无offload参数不虚构预算及非法limit拒绝。没有进行真实内存分配、挂载或GPU探测。新增native依赖原字节恢复仅限新Docker镜像构建，安装后及启动前仍校验SHA；镜像尚未构建。
