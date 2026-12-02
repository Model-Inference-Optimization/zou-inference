import asyncio
import gzip
import importlib.util
import json
from pathlib import Path
import unittest

from aiohttp import ClientSession, ClientTimeout, web
from aiohttp.test_utils import TestServer

HERE=Path(__file__).resolve().parent

def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,HERE/filename)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

parent=load('parent','gateway-parent.py')
new=load('candidate','gateway_observe.py')
KEY='local-fixture-key'
BODY=b'{"prompt":"PRIVATE_FIXTURE_PROMPT","stream":true}'

class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def compare(self, handler, *, method='POST', path='/v1/chat/completions', headers=None, body=BODY):
        results=[]
        for mod in (parent,new):
            observed=[];rows=[]
            async def origin(request):
                observed.append((request.method,str(request.rel_url),await request.read(),dict(request.headers)))
                return await handler(request)
            app=web.Application();app.router.add_route('*','/{tail:.*}',origin)
            async with TestServer(app) as up:
                async with TestServer(mod.create_app(KEY,rows.append,str(up.make_url('')).rstrip('/'))) as proxy:
                    async with ClientSession(auto_decompress=False,timeout=ClientTimeout(total=3)) as client:
                        h={'Authorization':'Bearer '+KEY,'X-Request-ID':'local-id-123','CF-Ray':'abc-LAX'}
                        if headers:h.update(headers)
                        try:
                            async with client.request(method,proxy.make_url(path),headers=h,data=body) as r:
                                status=r.status;response_headers=dict(r.headers)
                                data=await r.read();error=None
                        except Exception as e:
                            data=None;error=type(e).__name__
                    results.append({'status':status,'data':data,'error':error,'headers':response_headers,'observed':observed,'events':rows})
        a,b=results
        self.assertEqual((a['status'],a['data'],a['error']),(b['status'],b['data'],b['error']))
        self.assertEqual([(x[0],x[1],x[2]) for x in a['observed']],[(x[0],x[1],x[2]) for x in b['observed']])
        self.assertEqual([x['event'] for x in a['events']],[x['event'] for x in b['events']])
        self.assertNotIn('PRIVATE_FIXTURE_PROMPT',json.dumps(b['events']))
        self.assertNotIn(KEY,json.dumps(b['events']))
        return a,b

    async def test_binary_sse_payload_and_no_heartbeat(self):
        chunks=[b': upstream-comment\n\n',b'data: {"content":"hello"}\n\n',bytes(range(256)),b'data: [DONE]\n\n']
        async def origin(request):
            r=web.StreamResponse(headers={'Content-Type':'text/event-stream','X-Request-ID':'upstream-id-9','X-Fixture':'ok'})
            await r.prepare(request)
            for chunk in chunks:
                await r.write(chunk);await asyncio.sleep(.015)
            await r.write_eof();return r
        _,b=await self.compare(origin,path='/v1/chat/completions?fixture=1')
        self.assertEqual(b['data'],b''.join(chunks))
        e=b['events'][-1]
        self.assertEqual(e['phase'],'complete');self.assertEqual(e['incoming_request_id'],'local-id-123')
        self.assertEqual(e['incoming_cf_ray'],'abc-LAX');self.assertEqual(e['upstream_request_id'],'upstream-id-9')
        self.assertEqual(e['upstream_response_bytes'],len(b['data']));self.assertEqual(e['response_bytes'],len(b['data']))
        self.assertGreater(e['max_upstream_gap_s'],.005)
        self.assertGreaterEqual(e['last_successful_write_elapsed_s'],e['last_upstream_chunk_elapsed_s'])
        self.assertGreaterEqual(e['write_eof_done_elapsed_s'],e['write_eof_started_elapsed_s'])
        self.assertEqual(b['observed'][0][3]['X-Request-ID'],'local-id-123')
        self.assertNotIn('X-AgentX-Request-ID',b['headers'])

    async def test_compressed_bytes_not_decompressed(self):
        payload=gzip.compress(b'fixture\x00\xff'*100)
        async def origin(request):return web.Response(body=payload,headers={'Content-Encoding':'gzip'})
        _,b=await self.compare(origin)
        self.assertEqual(b['data'],payload);self.assertEqual(b['headers']['Content-Encoding'],'gzip')

    async def test_upstream_520_preserved(self):
        async def origin(request):return web.Response(status=520,body=b'fixture upstream error\n')
        _,b=await self.compare(origin)
        self.assertEqual(b['status'],520);self.assertEqual(b['events'][-1]['upstream_status'],520)

    async def test_get_and_hop_headers(self):
        async def origin(request):return web.Response(body=b'models',headers={'Connection':'X-Hop','X-Hop':'drop','X-End':'keep'})
        _,b=await self.compare(origin,method='GET',path='/v1/models',headers={'Connection':'X-Private-Hop','X-Private-Hop':'drop'},body=None)
        self.assertNotIn('X-Private-Hop',b['observed'][0][3]);self.assertNotIn('X-Hop',b['headers'])
        self.assertEqual(b['headers']['X-End'],'keep')

    async def test_rejected_path_and_unauthorized(self):
        async def origin(request):raise AssertionError('must not contact origin')
        _,b=await self.compare(origin,path='/not-allowed')
        self.assertEqual(b['status'],404);self.assertEqual(b['observed'],[])
        _,b=await self.compare(origin,headers={'Authorization':'Bearer wrong'})
        self.assertEqual(b['status'],401);self.assertEqual(b['observed'],[])

    async def test_upstream_disconnect_no_fabricated_done(self):
        async def origin(request):
            r=web.StreamResponse(headers={'Content-Length':'10000'});await r.prepare(request)
            await r.write(b'partial fixture');request.transport.close();return r
        _,b=await self.compare(origin)
        self.assertIsNotNone(b['error'])
        self.assertEqual(b['events'][-1]['event'],'stream_error')
        self.assertFalse(b['events'][-1]['completed'])

    async def test_client_cancellation_and_phase(self):
        rows=[];emitted=asyncio.Event();release=asyncio.Event()
        async def origin(request):
            r=web.StreamResponse();await r.prepare(request);await r.write(b'fixture first')
            emitted.set()
            await release.wait()
            try:await r.write_eof()
            except (ConnectionError,RuntimeError):pass
            return r
        upapp=web.Application();upapp.router.add_route('*','/{tail:.*}',origin)
        async with TestServer(upapp) as up:
            async with TestServer(new.create_app(KEY,rows.append,str(up.make_url('')).rstrip('/'))) as proxy:
                async with ClientSession() as client:
                    r=await client.post(proxy.make_url('/v1/chat/completions'),headers={'Authorization':'Bearer '+KEY},data=BODY)
                    await emitted.wait();self.assertEqual(await r.content.readexactly(13),b'fixture first')
                    r.close()
                    for _ in range(100):
                        if len(rows)>1:break
                        await asyncio.sleep(.005)
                    release.set()
                # TestServer does not enable handler_cancellation. Either form
                # must remain incomplete and must not fabricate completion.
                for _ in range(100):
                    if len(rows)>1:break
                    await asyncio.sleep(.005)
        self.assertNotEqual(rows[-1]['event'],'complete')
        self.assertIn(rows[-1]['phase'],['upstream_read','write_eof','downstream_write'])
        self.assertGreaterEqual(rows[-1]['response_bytes'],13)

    def test_correlation_id_allowlist(self):
        self.assertIsNone(new.safe_id('secret\nheader'));self.assertIsNone(new.safe_id('x'*129))
        self.assertIsNone(new.safe_id('a/b?token=secret'));self.assertEqual(new.safe_id('abc-123:zz'),'abc-123:zz')

if __name__=='__main__':unittest.main(verbosity=2)
