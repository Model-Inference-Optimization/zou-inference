import os
if os.environ.get('SYN_HUMMING_STARTUP')=='1':
    try:
        from c64_humming.bootstrap import install
        install()
    except BaseException:
        import traceback
        traceback.print_exc()
        raise SystemExit('Humming startup failed; no fallback')
