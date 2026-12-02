"""Authenticated task-local reset; ordinary model requests pass through."""
import hmac
import os
from starlette.responses import JSONResponse
class CacheReset:
    def __init__(self, app):
        self.app = app
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('path') != '/reset_prefix_cache':
            return await self.app(scope, receive, send)
        authorization = dict(scope.get('headers', [])).get(b'authorization', b'')
        expected = ('Bearer ' + os.environ['VLLM_API_KEY']).encode()
        if not hmac.compare_digest(authorization, expected):
            return await JSONResponse({'error':'unauthorized'}, status_code=401)(scope,receive,send)
        if scope.get('method') != 'POST':
            return await JSONResponse({'error':'POST required'},status_code=405)(scope,receive,send)
        client = scope['app'].state.engine_client
        success = bool(await client.reset_prefix_cache(False, False))
        return await JSONResponse({'success':success})(scope,receive,send)
