"""Local read-only v0.6 viewer with single-range MP4 seeks."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]/'runs/v6'


class Viewer(SimpleHTTPRequestHandler):
    root=ROOT
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(self.root),**kwargs)

    def list_directory(self,path):
        self.send_error(404)

    def send_head(self):
        path=Path(self.translate_path(self.path)).resolve()
        if not path.is_relative_to(self.root) or any(p.startswith('.') for p in path.relative_to(self.root).parts):
            self.send_error(404)
            return
        if path.suffix!='.mp4' or not path.is_file():
            return super().send_head()
        length=path.stat().st_size
        start,end=0,length-1
        limit=re.fullmatch(r'bytes=(\d{1,18})-(\d{0,18})',self.headers.get('Range',''))
        if limit:
            start=int(limit[1])
            if limit[2]:end=min(end,int(limit[2]))
            if end<start:
                self.send_response(416)
                self.send_header('Content-Range',f'bytes */{length}')
                self.end_headers()
                return
        self.send_response(206 if limit else 200)
        self.send_header('Content-Type','video/mp4')
        self.send_header('Accept-Ranges','bytes')
        if limit:self.send_header('Content-Range',f'bytes {start}-{end}/{length}')
        self.send_header('Content-Length',str(end-start+1))
        self.end_headers()
        if self.command=='GET':
            with path.open('rb') as video:
                video.seek(start)
                remaining=end-start+1
                try:
                    while remaining:
                        part=video.read(min(262144,remaining))
                        if not part:break
                        self.wfile.write(part)
                        remaining-=len(part)
                except (BrokenPipeError,ConnectionResetError):
                    pass  # Switching a video cancels the previous request.


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8767)
    args=parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Viewer) as http:
        print('http://127.0.0.1:%d/'%http.server_port,flush=True)
        http.serve_forever()
