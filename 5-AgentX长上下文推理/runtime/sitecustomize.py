import os,runpy
if os.environ.get('TASK4_RUNTIME') == '1':
    runpy.run_path('/home/zoujiarui/aiinfra/task4/runtime/reference_bootstrap.py')
    if os.environ.get('TASK4_PREFIX_AFFINITY') == '1':
        from task4_affinity import install
        install()
