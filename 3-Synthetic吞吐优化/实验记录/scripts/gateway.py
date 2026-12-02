from pathlib import Path
import importlib.util,json
from aiohttp import web
p=Path("/home/zoujiarui/aiinfra/task4/runtime/serving/gateway_direct_20261121.py")
spec=importlib.util.spec_from_file_location("syn_gateway",p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
auth=json.loads(Path("/home/zoujiarui/aiinfra/task4/docs/private-handoff/2026-11-21/bench-auth.json").read_text())
web.run_app(m.create_app(auth["model_gateway_key"],upstream="http://127.0.0.1:18011"),host="127.0.0.1",port=18012,access_log=None,print=None,handler_cancellation=True)
