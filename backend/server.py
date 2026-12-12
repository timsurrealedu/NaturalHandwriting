"""Start the local app. FastAPI is preferred; stdlib also supports offline setup."""
import argparse
import http.cookies
import ipaddress
import json
import logging
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse

from .schema import InvalidInput
from .service import Service

MAX_BODY=170_000_000


def local_peer(peer):
    try:return ipaddress.ip_address(peer).is_loopback
    except ValueError:return False


def authorized(service,headers):
    cookie=http.cookies.SimpleCookie()
    try:cookie.load(headers.get('cookie',''))
    except http.cookies.CookieError:return False
    token=headers.get('authorization','').removeprefix('Bearer ')
    if not token and 'nh_session' in cookie:token=cookie['nh_session'].value
    import secrets
    return secrets.compare_digest(token,service.token)


def handle(service,method,path,headers,raw,peer):
    try:
        host=urlparse('//'+headers.get('host','')).hostname or ''
        try:allowed=ipaddress.ip_address(host).is_private or ipaddress.ip_address(host).is_loopback
        except ValueError:allowed=host=='localhost'
        if not allowed:return 403,'application/json',b'{"error":"Use the local computer address."}',{}
        origin=headers.get('origin')
        if origin:
            source=urlparse(origin)
            origin_host=source.hostname
            source_port=source.port or (443 if source.scheme=='https' else 80)
            target_port=urlparse('//'+headers.get('host','')).port or 80
            same_host=origin_host==host or origin_host in ('localhost','127.0.0.1') and host in ('localhost','127.0.0.1')
            if not same_host or source_port!=target_port:
                return 403,'application/json',b'{"error":"Cross-origin requests are disabled."}',{}
        path=urlparse(path).path
        if len(raw)>MAX_BODY:raise InvalidInput('This request is too large.')
        body=json.loads(raw) if raw else {}
        if not isinstance(body,dict):raise InvalidInput('Send a JSON object.')
        if path=='/api/session' and method=='POST':
            token=service.pair(body.get('code'),peer,local_peer(peer))
            return 200,'application/json',b'{"paired":true}',{'Set-Cookie':f'nh_session={token}; Path=/; HttpOnly; SameSite=Strict'}
        if path.startswith('/api/'):
            if not authorized(service,headers):return 401,'application/json',b'{"error":"Pair this device with your computer."}',{}
            return service.dispatch(method,path,body)
        if method!='GET':return 405,'text/plain',b'Method not allowed',{}
        return service.static(path)
    except (InvalidInput,ValueError,TypeError,KeyError) as error:
        return 400,'application/json',json.dumps({'error':str(error)},ensure_ascii=False).encode(),{}
    except FileNotFoundError as error:return 404,'application/json',json.dumps({'error':str(error)}).encode(),{}
    except Exception:
        logging.exception('Local request failed')
        return 500,'application/json',b'{"error":"The local service could not complete this request. Your saved files are unchanged."}',{}


def fastapi_app(service):
    from fastapi import FastAPI,Request
    from fastapi.responses import Response
    app=FastAPI(title='NaturalHandwriting',docs_url=None,redoc_url=None,openapi_url=None)
    @app.api_route('/{path:path}',methods=['GET','POST','PATCH'])
    async def route(path:str,request:Request):
        size=request.headers.get('content-length','0')
        if not size.isdigit() or int(size)>MAX_BODY:return Response('Request too large',status_code=413)
        raw=bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw)>MAX_BODY:return Response('Request too large',status_code=413)
        import asyncio
        status,mime,data,headers=await asyncio.to_thread(handle,service,request.method,'/'+path,request.headers,bytes(raw),request.client.host)
        headers.update({'X-Content-Type-Options':'nosniff','Cache-Control':'no-store','Referrer-Policy':'no-referrer'})
        return Response(data,status_code=status,media_type=mime,headers=headers)
    return app


def stdlib_server(service,host,port):
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def dispatch(self):
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0<=size<=MAX_BODY:raise ValueError()
            except ValueError:
                self.send_error(413);self.close_connection=True;return
            raw=self.rfile.read(size) if size else b''
            headers={key.lower():value for key,value in self.headers.items()}
            status,mime,data,extra=handle(service,self.command,self.path,headers,raw,self.client_address[0])
            self.send_response(status)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            for key,value in extra.items():self.send_header(key,value)
            self.end_headers();self.wfile.write(data)
        do_GET=do_POST=do_PATCH=dispatch
        def log_message(self,format,*args):
            if args[1] not in ('200','201','202'):super().log_message(format,*args)
    server=ThreadingHTTPServer((host,port),Handler)
    server.daemon_threads=True
    print(f'NaturalHandwriting: http://{host}:{port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


def main():
    parser=argparse.ArgumentParser(description='Run NaturalHandwriting on this computer.')
    parser.add_argument('--lan',action='store_true',help='Allow paired devices on the local network.')
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    service=Service();service.lan=args.lan
    host='0.0.0.0' if args.lan else '127.0.0.1'
    try:
        import uvicorn
        app=fastapi_app(service)
    except ImportError:
        stdlib_server(service,host,args.port)
    else:uvicorn.run(app,host=host,port=args.port,log_level='warning',access_log=False)


if __name__=='__main__':main()
