"""Transparent HTTP/SSE proxy for two independent native PP2 model services.

Request/response entity bytes and end-to-end headers are forwarded unchanged.
RFC hop-by-hop headers, connection-listed headers and Host are connection-local.
Only /health, /v1/models and /metrics have aggregate readiness/observability logic.
No prompts, payloads, authorization headers or generated text are logged.
"""
import argparse
import asyncio
from contextlib import suppress
import json
import re
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web
from multidict import CIMultiDict
from yarl import URL

HOP = frozenset({"connection", "keep-alive", "proxy-authenticate",
                 "proxy-authorization", "te", "trailer", "transfer-encoding",
                 "upgrade", "proxy-connection"})
SAMPLE_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")


def forward_headers(headers, *, request=False):
    removed = HOP | {part.strip().lower() for value in headers.getall("Connection", [])
                     for part in value.split(",") if part.strip()}
    if request:
        removed = removed | {"host", "x-pp2-replica"}
    return CIMultiDict((key, value) for key, value in headers.items()
                      if key.lower() not in removed)


def add_replica_label(line, replica):
    """Preserve each real sample value/timestamp/exemplar; add one namespace label."""
    match = SAMPLE_NAME.match(line)
    if match is None:
        raise ValueError("unrecognized upstream Prometheus sample syntax")
    name = match.group(); position = match.end()
    labels = ""
    if position < len(line) and line[position] == "{":
        start = position + 1; position = start; quoted = escaped = False
        while position < len(line):
            character = line[position]
            if escaped:
                escaped = False
            elif character == "\\" and quoted:
                escaped = True
            elif character == '"':
                quoted = not quoted
            elif character == "}" and not quoted:
                break
            position += 1
        if position >= len(line):
            raise ValueError("unterminated upstream metric labels")
        labels = line[start:position]; position += 1
        if re.search(r"(?:^|,)\s*pp2_replica\s*=", labels):
            raise ValueError("upstream already owns pp2_replica label")
    suffix = line[position:]
    if not suffix or not suffix[0].isspace():
        raise ValueError("upstream metric sample lacks a value")
    return name + "{" + labels + ("," if labels else "") + f'pp2_replica="{replica}"' + "}" + suffix


def merge_metrics(payloads, upstreams):
    lines = []; definitions = {}
    for index, payload in enumerate(payloads):
        lines.append(f"# Genuine upstream metrics: pp2_replica={index} source={upstreams[index]}/metrics")
        for line in payload.decode("utf-8").splitlines():
            if not line:
                continue
            if line.startswith(("# HELP ", "# TYPE ", "# UNIT ")):
                parts = line.split(None, 3)
                key = tuple(parts[1:3])
                if key in definitions:
                    if definitions[key] != line:
                        raise ValueError("upstream metric definitions conflict")
                    continue
                definitions[key] = line; lines.append(line)
            elif line.startswith("# EOF"):
                continue
            elif line.startswith("#"):
                lines.append(line)
            else:
                lines.append(add_replica_label(line, index))
    return ("\n".join(lines) + "\n").encode("utf-8")


class ReplicaProxy:
    def __init__(self, upstreams, *, read_timeout=600):
        self.upstreams = tuple(value.rstrip("/") for value in upstreams)
        if len(self.upstreams) != 2:
            raise ValueError("exactly two independent replicas are required")
        self.read_timeout = read_timeout
        self.inflight = [0, 0]; self.next_index = 0
        self.session = None

    async def start(self, app):
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10,
                                          sock_read=self.read_timeout),
            connector=aiohttp.TCPConnector(limit=0, limit_per_host=0),
            auto_decompress=False, trust_env=False,
            skip_auto_headers={"User-Agent", "Accept-Encoding", "Content-Type"})

    async def close(self, app):
        if self.session is not None:
            await self.session.close()

    def choose(self, request):
        hint = request.headers.get("X-PP2-Replica")
        if hint is not None:
            if hint not in ("0", "1"):
                raise web.HTTPBadRequest(text="X-PP2-Replica must be 0 or 1")
            return int(hint)
        minimum = min(self.inflight)
        choices = [index for index in range(2) if self.inflight[index] == minimum]
        index = next((candidate for candidate in (self.next_index, 1-self.next_index)
                      if candidate in choices), choices[0])
        self.next_index = 1-index
        return index

    async def get_all(self, path, headers=None):
        async def get_one(upstream):
            async with self.session.get(upstream + path, headers=headers, allow_redirects=False) as response:
                return response.status, response.reason, forward_headers(response.headers), await response.read()
        return await asyncio.gather(*(get_one(upstream) for upstream in self.upstreams))

    async def control(self, request):
        try:
            health = await self.get_all("/health", forward_headers(request.headers, request=True))
            if not all(200 <= response[0] < 300 for response in health):
                raise web.HTTPServiceUnavailable(text="An independent replica is not healthy")
            if request.path == "/health":
                status, reason, headers, body = health[0]
                return web.Response(status=status, reason=reason, headers=headers, body=body)
            models = await self.get_all("/v1/models", forward_headers(request.headers, request=True))
            if not all(response[0] == 200 for response in models):
                raise web.HTTPServiceUnavailable(text="An independent replica model listing failed")
            identities = [sorted(model["id"] for model in json.loads(response[3])["data"])
                          for response in models]
            if not identities[0] or identities[0] != identities[1]:
                raise web.HTTPServiceUnavailable(text="Independent replica model IDs differ")
            status, reason, headers, body = models[0]
            return web.Response(status=status, reason=reason, headers=headers, body=body)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError):
            raise web.HTTPServiceUnavailable(text="Independent replica readiness check failed") from None

    async def prometheus(self, request):
        try:
            responses = await self.get_all("/metrics", forward_headers(request.headers, request=True))
            if not all(response[0] == 200 for response in responses):
                raise web.HTTPServiceUnavailable(text="An independent replica metrics endpoint failed")
            body = merge_metrics([response[3] for response in responses], self.upstreams)
            return web.Response(body=body, headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"})
        except (aiohttp.ClientError, asyncio.TimeoutError, UnicodeError, ValueError):
            raise web.HTTPServiceUnavailable(text="Independent replica metrics collection failed") from None

    async def forward(self, request):
        index = self.choose(request); self.inflight[index] += 1
        upstream = None; disconnect = None; prepared = False; response = None
        try:
            headers = forward_headers(request.headers, request=True)
            # Streaming the entity preserves bytes and avoids buffering the request.
            upstream = await self.session.request(
                request.method, URL(self.upstreams[index] + request.raw_path, encoded=True),
                headers=headers, data=request.content.iter_any() if request.can_read_body else None,
                allow_redirects=False)
            response = web.StreamResponse(status=upstream.status, reason=upstream.reason,
                                           headers=forward_headers(upstream.headers))
            await response.prepare(request); prepared = True
            async def close_if_disconnected():
                while True:
                    await asyncio.sleep(.1)
                    if request.transport is None or request.transport.is_closing():
                        upstream.close()
                        return
            disconnect = asyncio.create_task(close_if_disconnected())
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError, OSError):
            if not prepared:
                raise web.HTTPBadGateway(text="Independent replica transport failed") from None
            # An error after SSE/HTTP headers must terminate the stream, never append
            # invented model content or replace a partial response with a fake success.
            if request.transport is not None:
                request.transport.close()
            return response
        finally:
            if disconnect is not None:
                disconnect.cancel()
                with suppress(asyncio.CancelledError):
                    await disconnect
            if upstream is not None:
                upstream.close()
            self.inflight[index] -= 1


def create_app(upstreams=("http://127.0.0.1:18021", "http://127.0.0.1:18022"), *, read_timeout=600):
    proxy = ReplicaProxy(upstreams, read_timeout=read_timeout)
    app = web.Application(client_max_size=0, handler_args={"auto_decompress": False})
    app["replica_proxy"] = proxy
    app.on_startup.append(proxy.start); app.on_cleanup.append(proxy.close)
    app.router.add_get("/health", proxy.control)
    app.router.add_get("/v1/models", proxy.control)
    app.router.add_get("/metrics", proxy.prometheus)
    app.router.add_route("*", "/{path:.*}", proxy.forward)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18011)
    parser.add_argument("--upstreams", nargs=2, default=["http://127.0.0.1:18021", "http://127.0.0.1:18022"])
    parser.add_argument("--read-timeout", type=float, default=600)
    args = parser.parse_args()
    if args.host != "127.0.0.1" or args.port != 18011:
        parser.error("this prepared proxy binds only localhost:18011")
    expected = {("http", "127.0.0.1", 18021), ("http", "127.0.0.1", 18022)}
    actual = {(urlsplit(url).scheme, urlsplit(url).hostname, urlsplit(url).port) for url in args.upstreams}
    if actual != expected:
        parser.error("only the two prepared independent localhost replica endpoints are allowed")
    web.run_app(create_app(args.upstreams, read_timeout=args.read_timeout),
                host=args.host, port=args.port, access_log=None,
                handler_cancellation=True, print=None)


if __name__ == "__main__":
    main()
