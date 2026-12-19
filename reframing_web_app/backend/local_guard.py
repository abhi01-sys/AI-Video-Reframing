"""Phase 130: bounded local upload admission before multipart parsing."""
import asyncio
from tempfile import SpooledTemporaryFile
from threading import Lock
from time import monotonic
from starlette.responses import JSONResponse

class UploadGateMiddleware:
    def __init__(self,app,limit,worker_busy):
        self.app=app;self.limit=limit;self.worker_busy=worker_busy;self.gate=Lock()
    async def __call__(self,scope,receive,send):
        if scope.get("type")!="http" or scope.get("path")!="/api/jobs" or scope.get("method")!="POST":
            return await self.app(scope,receive,send)
        if self.worker_busy() or not self.gate.acquire(blocking=False):
            return await JSONResponse({"detail":"Another upload or video job is active."},status_code=409)(scope,receive,send)
        maximum=self.limit();seen=0
        try:
            for k,v in scope.get("headers",[]):
                if k.lower()==b"content-length":
                    try:length=int(v)
                    except ValueError:return await JSONResponse({"detail":"Invalid Content-Length."},status_code=400)(scope,receive,send)
                    if length<0:return await JSONResponse({"detail":"Invalid Content-Length."},status_code=400)(scope,receive,send)
                    if length>maximum:return await JSONResponse({"detail":"Request body exceeds upload limit."},status_code=413)(scope,receive,send)
            # Pre-spool bounded chunks so the multipart parser cannot swallow a
            # streaming-limit exception as HTTP 400 or retain a partial upload.
            # Up to 1 MiB in RAM; larger bodies use an OS temp file.
            with SpooledTemporaryFile(max_size=1024*1024,mode="w+b") as spool:
                deadline=monotonic()+90
                while True:
                    remaining=deadline-monotonic()
                    if remaining<=0:return await JSONResponse({"detail":"Upload timed out."},status_code=408)(scope,receive,send)
                    try:event=await asyncio.wait_for(receive(),min(15,remaining))
                    except asyncio.TimeoutError:return await JSONResponse({"detail":"Upload timed out."},status_code=408)(scope,receive,send)
                    if event.get("type")=="http.disconnect":return
                    if event.get("type")!="http.request":continue
                    chunk=event.get("body",b"");seen+=len(chunk)
                    if seen>maximum:return await JSONResponse({"detail":"Request body exceeds upload limit."},status_code=413)(scope,receive,send)
                    await asyncio.to_thread(spool.write,chunk)
                    if not event.get("more_body",False):break
                spool.seek(0);remaining=seen;sent_end=False
                async def replay():
                    nonlocal remaining,sent_end
                    if sent_end:return await receive()
                    chunk=await asyncio.to_thread(spool.read,min(remaining,64*1024))
                    remaining-=len(chunk);sent_end=remaining==0
                    return {"type":"http.request","body":chunk,"more_body":not sent_end}
                return await self.app(scope,replay,send)
        finally:self.gate.release()

def security_headers(response):
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="DENY"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["Permissions-Policy"]="camera=(), microphone=(), geolocation=()"
    response.headers["Cache-Control"]="no-store"
    response.headers["Content-Security-Policy"]=(
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
    return response
