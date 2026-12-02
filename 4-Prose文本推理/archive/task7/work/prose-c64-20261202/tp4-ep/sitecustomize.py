"""Scoped TP4EP bootstrap. No torch/vLLM import until the native module loads."""
import os
if os.environ.get('PROSE_ENABLE_B12X_TP4_EP')=='1':
    try:
        from tp4_ep_bootstrap import install
        install()
    except BaseException as error:
        import sys
        print('[prose-tp4-ep] '+type(error).__name__+': '+str(error),file=sys.stderr,flush=True)
        os._exit(78)
