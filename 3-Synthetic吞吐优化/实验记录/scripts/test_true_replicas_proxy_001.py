"""CPU/mock-only proxy tests; never points at model service ports.

Run with the existing aiohttp venv:
  python -B c64-true-replicas-proxy-test.py /path/to/c64-true-replicas-proxy.py
All three test HTTP servers bind ephemeral localhost ports.
"""
import asyncio
import importlib.util
import json
import gzip
from pathlib import Path
import sys
import unittest

import aiohttp
from aiohttp import web
from yarl import URL

PROXY_PATH = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path(__file__).with_name("c64-true-replicas-proxy.py")
spec = importlib.util.spec_from_file_location("independent_pp2_proxy", PROXY_PATH)
proxy_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(proxy_module)


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    async def start_app(self, app):
        runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
        await runner.setup(); site = web.TCPSite(runner, "127.0.0.1", 0); await site.start()
        self.runners.append(runner)
        return "http://127.0.0.1:" + str(site._server.sockets[0].getsockname()[1])

    async def asyncSetUp(self):
        self.runners = []; self.states = []; self.release = asyncio.Event()
        for index in range(2):
            state = {"healthy": True, "model": "original-model", "requests": [],
                     "cancelled": asyncio.Event(), "stream_started": asyncio.Event()}
            self.states.append(state)
            app = web.Application(handler_args={"auto_decompress": False})
            async def health(request, state=state):
                return web.Response(status=200 if state["healthy"] else 503,
                                    body=b"health-original", headers={"X-Health": "native"})
            async def models(request, state=state):
                return web.json_response({"object": "list", "data": [{"id": state["model"], "object": "model"}]},
                                         headers={"X-Model": "native"})
            async def metrics(request, index=index):
                return web.Response(text='# HELP vllm:num_requests_running Running.\n# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{engine="0",note="brace}quote\\\""} 0\nvllm:num_requests_waiting{engine="0"} 0\nplain_total '+str(index+3)+' 123\n',
                                    content_type="text/plain")
            async def echo(request, state=state, index=index):
                body = await request.read()
                state["requests"].append({"body": body, "headers": request.headers.copy(), "raw_path": request.raw_path})
                response = web.Response(body=body, status=207, reason="Native Result",
                                        headers={"Content-Type": "application/octet-stream", "X-Replica": str(index),
                                                 "X-End-To-End": "unchanged", "Retry-After": "7"})
                response.headers.add("Set-Cookie", "a=1"); response.headers.add("Set-Cookie", "b=2")
                return response
            async def sse(request, state=state):
                state["requests"].append({"body": await request.read(), "headers": request.headers.copy()})
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "X-Model-Header": "native"})
                await response.prepare(request)
                await response.write(b'data: {"token":"A","usage":null}\n\n')
                state["stream_started"].set(); await self.release.wait()
                await response.write(b'data: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')
                await response.write_eof(); return response
            async def cancellation(request, state=state):
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"}); await response.prepare(request)
                await response.write(b'data: first\n\n'); state["stream_started"].set()
                try:
                    while True:
                        await asyncio.sleep(.05)
                        await response.write(b': heartbeat\n\n')
                except (asyncio.CancelledError, ConnectionResetError):
                    state["cancelled"].set(); raise
            app.router.add_get("/health", health); app.router.add_get("/v1/models", models)
            app.router.add_get("/metrics", metrics); app.router.add_route("*", "/echo", echo)
            app.router.add_post("/v1/completions", sse); app.router.add_post("/cancel", cancellation)
            state["url"] = await self.start_app(app)
        self.proxy = proxy_module.create_app([state["url"] for state in self.states], read_timeout=10)
        self.url = await self.start_app(self.proxy)
        self.client = aiohttp.ClientSession(auto_decompress=False)

    async def asyncTearDown(self):
        self.release.set(); await self.client.close()
        for runner in reversed(self.runners):
            await runner.cleanup()

    async def test_body_headers_status_query_and_balancing(self):
        original = b'{"prompt":[1,2,3], "cache_salt":"unchanged", "stream":true}\n\x00'
        seen = []
        for _ in range(2):
            async with self.client.post(URL(self.url + "/echo?x=a%2Fb&x=2", encoded=True), data=original,
                                        headers={"Content-Type": "application/octet-stream", "Authorization": "mock-only", "X-Caller": "kept"}) as response:
                self.assertEqual(response.status, 207); self.assertEqual(response.reason, "Native Result")
                self.assertEqual(await response.read(), original)
                self.assertEqual(response.headers["X-End-To-End"], "unchanged")
                self.assertEqual(response.headers.getall("Set-Cookie"), ["a=1", "b=2"])
                self.assertEqual(response.headers["Retry-After"], "7")
                seen.append(response.headers["X-Replica"])
        self.assertEqual(seen, ["0", "1"])
        for state in self.states:
            self.assertEqual(state["requests"][0]["body"], original)
            self.assertEqual(state["requests"][0]["raw_path"], "/echo?x=a%2Fb&x=2")
            self.assertEqual(state["requests"][0]["headers"]["Authorization"], "mock-only")
            self.assertEqual(state["requests"][0]["headers"]["X-Caller"], "kept")

    async def test_encoded_request_body_is_not_decompressed(self):
        original = gzip.compress(b'{"prompt":[9,8],"cache_salt":"kept"}')
        async with self.client.post(self.url+"/echo", data=original,
                                    headers={"Content-Type": "application/json", "Content-Encoding": "gzip", "X-PP2-Replica": "0"}) as response:
            self.assertEqual(await response.read(), original)
        request = self.states[0]["requests"][0]
        self.assertEqual(request["body"], original)
        self.assertEqual(request["headers"]["Content-Encoding"], "gzip")
        self.assertEqual(request["headers"]["Content-Length"], str(len(original)))

    async def test_sse_is_incremental_and_entity_usage_unchanged(self):
        body = b'{"prompt":[99],"stream":true}'
        async with self.client.post(self.url+"/v1/completions", data=body,
                                    headers={"Content-Type": "application/json", "X-PP2-Replica": "1"}) as response:
            first = await asyncio.wait_for(response.content.readuntil(b"\n\n"), 1)
            self.assertEqual(first, b'data: {"token":"A","usage":null}\n\n')
            self.assertEqual(response.headers["X-Model-Header"], "native")
            self.assertFalse(self.release.is_set())
            self.release.set(); rest = await response.read()
            self.assertEqual(rest, b'data: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')
        self.assertEqual(self.states[1]["requests"][0]["body"], body)
        self.assertNotIn("X-PP2-Replica", self.states[1]["requests"][0]["headers"])

    async def test_disconnect_closes_upstream_and_releases_inflight(self):
        response = await self.client.post(self.url+"/cancel", data=b"unchanged", headers={"X-PP2-Replica": "0"})
        self.assertEqual(await response.content.readuntil(b"\n\n"), b'data: first\n\n')
        response.close()
        await asyncio.wait_for(self.states[0]["cancelled"].wait(), 2)
        for _ in range(30):
            if self.proxy["replica_proxy"].inflight == [0, 0]:
                break
            await asyncio.sleep(.05)
        self.assertEqual(self.proxy["replica_proxy"].inflight, [0, 0])

    async def test_health_models_and_real_metric_namespace(self):
        async with self.client.get(self.url+"/health") as response:
            self.assertEqual(response.status, 200); self.assertEqual(await response.read(), b"health-original")
        async with self.client.get(self.url+"/metrics") as response:
            self.assertEqual(response.status, 200); text = await response.text()
            self.assertEqual(text.count("# HELP vllm:num_requests_running"), 1)
            self.assertIn('plain_total{pp2_replica="0"} 3 123', text)
            self.assertIn('plain_total{pp2_replica="1"} 4 123', text)
            rows = [line for line in text.splitlines() if line.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{"))]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(line.endswith(" 0") for line in rows))
        async with self.client.get(self.url+"/v1/models") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())["data"][0]["id"], "original-model")
            self.assertEqual(response.headers["X-Model"], "native")
        self.states[1]["healthy"] = False
        for route in ("/health", "/v1/models"):
            async with self.client.get(self.url+route) as response:self.assertEqual(response.status, 503)
        self.states[1]["healthy"] = True; self.states[1]["model"] = "different-model"
        async with self.client.get(self.url+"/v1/models") as response:self.assertEqual(response.status, 503)


if __name__ == "__main__":
    unittest.main(verbosity=2)
