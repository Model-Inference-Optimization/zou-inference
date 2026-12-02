"""Opt-in FP8 SUM plus the original pinned TP4/EP4 expert adapter."""
import os

if os.environ.get('PROSE_FP8_TP_SUM') == '1':
    try:
        from fp8_bootstrap import install
        install()
        from tp4_ep_bootstrap import install as install_ep
        install_ep()
    except BaseException as error:
        import sys
        print('[prose-fp8-sum] ' + type(error).__name__ + ': ' + str(error),
              file=sys.stderr, flush=True)
        os._exit(78)
