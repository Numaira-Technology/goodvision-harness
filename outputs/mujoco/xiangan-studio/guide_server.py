"""Local-only guide. Serve the selected media for two hours."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,unquote
from time import monotonic
import mimetypes,re
root=Path(__file__).resolve().parent.parent
files=['xiangan-guide.html','xiangan-reference/05-值机岛与环形屏.jpg',
       'xiangan-unified/compare.mp4','xiangan-unified/preview.jpg',
       'xiangan-unified/fall/replay.html','xiangan-studio/XiangAn-T1.html',
       *(f'xiangan-studio/view-{i}.png' for i in [4,6,7])]
paths={'/'+name:root/name for name in files}
paths['/']=paths['/xiangan-guide.html']
class Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        path=paths.get(unquote(urlsplit(self.path).path))
        if path is None or not path.is_file():
            self.send_error(404)
            return
        size=path.stat().st_size
        start,end=0,size-1
        partial=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
        if partial:
            start=int(partial[1]);end=min(end,int(partial[2] or end))
            if start>end:
                self.send_error(416)
                return
        self.send_response(206 if partial else 200)
        if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Type',mimetypes.guess_type(path)[0])
        self.send_header('Content-Length',str(end-start+1))
        self.end_headers()
        return path,start,end-start+1
    def do_GET(self):
        result=self.do_HEAD()
        if not result:return
        path,start,left=result
        with path.open('rb') as f:
            f.seek(start)
            while left:
                chunk=f.read(min(left,65536))
                if not chunk:break
                try:self.wfile.write(chunk)
                except (BrokenPipeError,ConnectionResetError):return
                left-=len(chunk)
if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',8766),Handler) as server:
        server.timeout=10
        stop=monotonic()+7200
        print('http://127.0.0.1:8766/')
        while monotonic()<stop:server.handle_request()
