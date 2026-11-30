"""Opt-in factory patch for fresh task3 workers, before any model warmup."""
from pathlib import Path
import hashlib,json,sys

def verify_sources():
    r=Path(__file__).resolve().parent
    m=json.loads((r/'generation.json').read_text())
    if hashlib.sha256(Path(m['source']).read_bytes()).hexdigest()!=m['source_sha256']:
        raise RuntimeError('Source phase1 drift')
    for name,digest in m['generated_sha256'].items():
        if hashlib.sha256((r/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Candidate source drift: '+name)
    return m

def make_compile_wrapper(original, candidate_class, source_digest):
    from b12x._lib.compiler import KernelCompileSpec
    def compile_candidate(func, *args, **kwargs):
        backend = getattr(func, '_kernel', None)
        phase1 = getattr(backend, 'materialized_phase1_kernel', None)
        if isinstance(phase1, candidate_class) and phase1.task3_register_epilogue:
            spec = kwargs.get('compile_spec')
            if spec is None:
                raise RuntimeError('Candidate integration requires explicit compile spec')
            kwargs['compile_spec'] = KernelCompileSpec.from_key(
                'task3.materialized_fc1.regquant.frontend', 1,
                (spec.json_key, source_digest))
        return original(func, *args, **kwargs)
    compile_candidate._task3_materialized_regquant = True
    return compile_candidate

def install_factory(worker=None):
    # WorkerWrapperBase calls the extension after init_device, before load_model.
    import torch
    if worker is None:
        if torch.cuda.is_initialized():
            raise RuntimeError('Pass a fresh worker after device initialization')
    else:
        runner = getattr(worker, 'model_runner', None)
        if runner is None or getattr(runner, 'model', None) is not None:
            raise RuntimeError('Install only before worker model loading')
        if getattr(runner, 'cudagraph_manager', None) is not None:
            raise RuntimeError('Install before graph initialization')
    manifest=verify_sources()
    from b12x.moe._shared.kernels import dynamic, w4a8_phase1
    from b12x._lib import compiler
    from .phase1_register import W4A8MaterializedPhase1Kernel as candidate
    original=w4a8_phase1.W4A8MaterializedPhase1Kernel
    if original.__module__==candidate.__module__:
        raise RuntimeError('Factory already installed')
    original_compile=compiler.compile
    if getattr(original_compile,'_task3_materialized_regquant',False):
        raise RuntimeError('Compiler already wrapped')
    source_digest=hashlib.sha256(json.dumps(manifest['generated_sha256'],sort_keys=True).encode()).hexdigest()
    wrapped_compile=make_compile_wrapper(original_compile,candidate,source_digest)
    compiler_modules=[]
    task3=Path(__file__).resolve().parents[3]
    import b12x
    package_root=Path(b12x.__file__).resolve().parent
    def reviewed_module(path):
        path=Path(path).resolve()
        return path.is_relative_to(task3) or path.is_relative_to(package_root)
    for name,module in list(sys.modules.items()):
        path=getattr(module,'__file__',None)
        if path and reviewed_module(path):
            for attr in ('compile','b12x_compile'):
                if getattr(module,attr,None) is original_compile:
                    setattr(module,attr,wrapped_compile)
                    compiler_modules.append(name+'.'+attr)
    changed=[]
    # Existing task3 frontends may already bind the original factory. Replace
    # only its exact identity; future imports use the package binding below.
    for name,module in list(sys.modules.items()):
        if getattr(module,'W4A8MaterializedPhase1Kernel',None) is original:
            path=getattr(module,'__file__',None)
            if path and reviewed_module(path):
                module.W4A8MaterializedPhase1Kernel=candidate
                changed.append(name)
    if w4a8_phase1.W4A8MaterializedPhase1Kernel is not candidate:
        raise RuntimeError('Source module is not in task3 runtime')
    return {'candidate':manifest['candidate'],'factory_modules':changed,
        'compiler_modules':compiler_modules,'compile_spec_source_digest':source_digest,
        'GPU_gate_passed':False,'full_model_qualified':False,
        'requires_fresh_workers':True}
