#!/usr/bin/env python3
"""Dedicated byte-preserving AgentX gateway. Credentials are loaded only at runtime."""
import argparse
import asyncio
import datetime as dt
import hmac
import json
import re
from pathlib import Path
import time
import uuid

from aiohttp import ClientSession,ClientTimeout,TCPConnector,web
from multidict import CIMultiDict

AUTH=Path('/home/zoujiarui/aiinfra/task4/docs/private-handoff/2026-11-21/bench-auth.json')
UPSTREAM='http://127.0.0.1:18131'
ALLOWED={('GET','/v1/models'),('POST','/v1/chat/completions'),('POST','/v1/completions')}
HOP={'connection','keep-alive','proxy-authenticate','proxy-authorization','te','trailer','transfer-encoding','upgrade','proxy-connection'}


def filtered_headers(headers,request=False):
    excluded=HOP|{part.strip().lower() for value in headers.getall('Connection',[]) for part in value.split(',') if part.strip()}
    if request:excluded.add('host')
    return CIMultiDict((key,value) for key,value in headers.items() if key.lower() not in excluded)



def safe_id(value):
    """Log only bounded opaque correlation IDs, never arbitrary header text."""
    return value if isinstance(value,str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}',value) else None


def create_app(key,eventlog,upstream=UPSTREAM):
    """Inject key/upstream/event sink for local tests; production CLI fixes loopback endpoints."""
    if not isinstance(key,str) or not key:raise ValueError('Missing model gateway credential')
    app=web.Application(client_max_size=64*1024**2)
    async def lifecycle(app):
        session=ClientSession(timeout=ClientTimeout(total=3600),
            connector=TCPConnector(limit=512,limit_per_host=0,force_close=True),
            auto_decompress=False,trust_env=False,raise_for_status=False,
            skip_auto_headers={'User-Agent','Accept','Accept-Encoding','Content-Type'})
        # aiohttp may retry a stale keepalive GET once internally. Disable it
        # when supported, in addition to force_close; POST is never retried.
        if hasattr(session,'_retry_connection'):session._retry_connection=False
        app['upstream_session']=session
        yield
        await session.close()
    app.cleanup_ctx.append(lifecycle)
    async def health(request):return web.Response(text='ok\n')
    async def proxy(request):
        started=time.monotonic();rid=uuid.uuid4().hex
        state={'request_id':rid,'path':request.path,'started_monotonic':started,
               'upstream_status':None,'request_bytes':0,'response_bytes':0,
               'first_chunk_elapsed_s':None,
               'upstream_headers_elapsed_s':None,'downstream_headers_elapsed_s':None,
               'upstream_chunks':0,'upstream_response_bytes':0,
               'last_upstream_chunk_elapsed_s':None,'max_upstream_gap_s':0.0,
               'last_successful_write_elapsed_s':None,'last_write_started_elapsed_s':None,
               'max_write_await_s':0.0,'total_write_await_s':0.0,
               'max_read_await_s':0.0,'total_read_await_s':0.0,
               'write_eof_started_elapsed_s':None,'write_eof_done_elapsed_s':None,
               'phase':'request',
               'incoming_request_id':safe_id(request.headers.get('X-Request-ID')),
               'incoming_cf_ray':safe_id(request.headers.get('CF-Ray')),
               'upstream_request_id':None}
        def emit(event,**extra):
            eventlog({'event':event,'utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                      'monotonic':time.monotonic(),'elapsed_s':time.monotonic()-started,**state,**extra})
        emit('start')
        if (request.method,request.path) not in ALLOWED:
            emit('rejected',status=404,completed=True);raise web.HTTPNotFound()
        supplied=request.headers.get('Authorization','')
        if not hmac.compare_digest(supplied,'Bearer '+key):
            emit('rejected',status=401,completed=True);raise web.HTTPUnauthorized(headers={'WWW-Authenticate':'Bearer'})
        response=None
        async def body():
            async for chunk in request.content.iter_any():
                state['request_bytes']+=len(chunk)
                # Streaming request readers bypass Application's read() limit.
                if state['request_bytes']>64*1024**2:raise web.HTTPRequestEntityTooLarge(max_size=64*1024**2,actual_size=state['request_bytes'])
                yield chunk
        try:
            async with app['upstream_session'].request(request.method,upstream+request.rel_url.path_qs,
                    headers=filtered_headers(request.headers,request=True),
                    data=body() if request.can_read_body else None,allow_redirects=False) as source:
                state['upstream_status']=source.status
                state['upstream_headers_elapsed_s']=time.monotonic()-started
                state['upstream_request_id']=safe_id(source.headers.get('X-Request-ID'))
                response=web.StreamResponse(status=source.status,reason=source.reason,
                                            headers=filtered_headers(source.headers))
                state['phase']='downstream_headers'
                await response.prepare(request)
                state['downstream_headers_elapsed_s']=time.monotonic()-started
                iterator=source.content.iter_any().__aiter__()
                while True:
                    state['phase']='upstream_read'
                    read_start=time.monotonic()
                    try:
                        chunk=await iterator.__anext__()
                    except StopAsyncIteration:
                        break
                    finally:
                        read_await=time.monotonic()-read_start
                        state['max_read_await_s']=max(state['max_read_await_s'],read_await)
                        state['total_read_await_s']+=read_await
                    received=time.monotonic()-started
                    previous=state['last_upstream_chunk_elapsed_s']
                    if previous is not None:
                        state['max_upstream_gap_s']=max(state['max_upstream_gap_s'],received-previous)
                    if state['first_chunk_elapsed_s'] is None:state['first_chunk_elapsed_s']=received
                    state['last_upstream_chunk_elapsed_s']=received
                    state['upstream_chunks']+=1
                    state['upstream_response_bytes']+=len(chunk)
                    state['phase']='downstream_write'
                    write_start=time.monotonic()
                    state['last_write_started_elapsed_s']=write_start-started
                    try:
                        await response.write(chunk)
                    finally:
                        write_await=time.monotonic()-write_start
                        state['max_write_await_s']=max(state['max_write_await_s'],write_await)
                        state['total_write_await_s']+=write_await
                    state['last_successful_write_elapsed_s']=time.monotonic()-started
                    state['response_bytes']+=len(chunk)
                state['phase']='write_eof'
                state['write_eof_started_elapsed_s']=time.monotonic()-started
                await response.write_eof()
                state['write_eof_done_elapsed_s']=time.monotonic()-started
                state['phase']='complete'
                emit('complete',status=source.status,completed=True)
                return response
        except asyncio.CancelledError:
            emit('client_cancelled',completed=False,exception_class='CancelledError')
            raise
        except BaseException as error:
            # Do not echo exception text: URLs or transport details may be sensitive.
            emit('stream_error' if response is not None and response.prepared else 'upstream_error',
                 completed=False,exception_class=type(error).__name__)
            if response is not None and response.prepared:
                # Preserve an incomplete stream as a transport failure; never
                # fabricate DONE, tokens, heartbeat or graceful completion.
                if request.transport is not None:request.transport.close()
                raise
            if isinstance(error,web.HTTPException):raise
            raise web.HTTPBadGateway(text='upstream transport failure\n') from None
    app.router.add_get('/health',health)
    app.router.add_route('*','/{tail:.*}',proxy)
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--event-log',type=Path,required=True)
    args=parser.parse_args()
    # Exact known credential file; never copy it, print it or expose it in args.
    key=json.loads(AUTH.read_text())['model_gateway_key']
    args.event_log.parent.mkdir(parents=True,exist_ok=True)
    with args.event_log.open('x',buffering=1) as stream:
        def emit(row):stream.write(json.dumps(row,separators=(',',':'))+'\n')
        web.run_app(create_app(key,emit),host='127.0.0.1',port=18132,
                    access_log=None,print=None,handler_cancellation=True,
                    shutdown_timeout=10,keepalive_timeout=3600)


if __name__=='__main__':main()
