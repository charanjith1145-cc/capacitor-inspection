"""Local, offline capacitor inspection dashboard. No hardware control."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from threading import Thread, Lock
from types import SimpleNamespace
import json, time, uuid, argparse, webbrowser, os, sys, ipaddress
import cv2
from inspect_video import models
from auto_box_replay import run
from live import FileSource, CameraSource, Session

ROOT=Path(__file__).resolve().parent
WEB=ROOT/'web'
SAMPLES={'confirmed_50': ROOT/'samples/confirmed_50.mp4',
         'suspected_underfilled': ROOT/'samples/suspected_underfilled.mp4'}
MAX_UPLOAD=150*1024*1024
UPLOADS=ROOT/'uploads'
RESULTS=ROOT/'results'
lock=Lock()
state={'phase':'idle','run_id':None,'source':None,'frame':0,'total':0,'box_id':None,'geometry':'NO_BOX','latest_sample':None,'records':[],'faults':[],'stop_requested':None,'capacitor_calls':0,'box_ms':None,'capacitor_ms':None,'image_version':0}
image=None
evidence_image=None
clean_image=None
report=None
uploaded={}
worker_models=None
THREADS=4
OCCLUSION=False
session=None            # live (asynchronous) inspection
CAMERAS={'webcam':0,'webcam:1':1,'webcam:2':2}
PLAYLISTS={'white_then_white':['confirmed_50','confirmed_50'],
           'white_then_underfilled':['confirmed_50','suspected_underfilled']}

def live_busy():
    return session is not None and session.thread.is_alive()

def save_live(s):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/f'live_{s.run_id}.json').write_text(json.dumps(s.state(),indent=2),encoding='utf-8')

def phone_url(text):
    """Accept only an http stream on the local network, e.g. 192.168.1.5:8080."""
    if not isinstance(text,str) or not text.strip():raise ValueError('Enter the address shown by IP Webcam')
    text=text.strip()
    u=urlsplit(text if '://' in text else 'http://'+text)
    try:ip=ipaddress.ip_address(u.hostname or '');port=u.port or 8080
    except ValueError:raise ValueError('Address must look like 192.168.1.5:8080')
    if u.scheme!='http' or not ip.is_private or u.username:raise ValueError('Use a local network http address without a login')
    return f'http://{ip}:{port}/video'

def start_live(req):
    global session,worker_models
    key=req.get('source');speed=req.get('speed',1)
    if speed not in (0.5,1,1.5,2):raise ValueError('Speed must be 0.5, 1, 1.5 or 2')
    if not isinstance(key,str):raise ValueError('Unknown source')
    with lock:
        if live_busy() or state['phase'] in ('loading','running'):return None
        if key=='phone':source=CameraSource(phone_url(req.get('url')))
        elif key in CAMERAS:source=CameraSource(CAMERAS[key])
        elif key in PLAYLISTS:source=FileSource([SAMPLES[k] for k in PLAYLISTS[key]],speed)
        elif key in SAMPLES:source=FileSource([SAMPLES[key]],speed)
        elif key in uploaded:source=FileSource([uploaded[key][0]],speed)
        else:raise ValueError('Unknown video')
        if worker_models is None:worker_models=models(THREADS)
        session=Session(source,*worker_models,use_roi=req.get('roi') is True,on_done=save_live)
        session.start()
        return session.run_id

def worker(source,run_id):
    global image,evidence_image,clean_image,report,worker_models
    try:
        if worker_models is None:worker_models=models(THREADS)
        box,caps=worker_models
        with lock:state['phase']='running'
        def on_frame(v,s):
            global image,evidence_image,clean_image
            # Keep displayed image and the exact frame's count together.
            if v.shape[1]>1100:
                v=cv2.resize(v,(1100,round(v.shape[0]*1100/v.shape[1])),interpolation=cv2.INTER_AREA)
            ok,buf=cv2.imencode('.jpg',v,[cv2.IMWRITE_JPEG_QUALITY,83])
            sample=s.pop('sample')
            with lock:
                state.update(s)
                state['current_sample']=None if sample is None else {k:sample[k] for k in ('frame','raw','supported')}
                if sample is not None:state['latest_sample']=state['current_sample']
                if ok:
                    image=buf.tobytes();state['image_version']+=1
                    if sample is not None:
                        evidence_image=image
                        state['evidence_frame']=sample['frame']
                        if sample['raw']==sample['supported']==50:
                            clean_image=image
                            state['clean_frame']=sample['frame']
        a=SimpleNamespace(clear_gap=5,track_stride=3,count_stride=3,box_conf=.55,full_conf=.65,box_imgsz=416,cap_imgsz=1280,cap_conf=.6,verbose=False)
        start=time.perf_counter()
        r,t=run(source,box,caps,a,False,on_frame=on_frame)
        r['occlusion_experiment']=OCCLUSION
        r['elapsed_seconds']=round(time.perf_counter()-start,2)
        result={'result':r,'timeline':t}
        RESULTS.mkdir(exist_ok=True)
        (RESULTS/f'{run_id}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        with lock:
            report=result
            state.update(phase='complete',frame=r['frames'],records=r['records'],faults=r['faults'],
                         stop_requested=r['stop_requested'],box_ms=r['box_detector_ms_median'],
                         capacitor_ms=r['capacitor_ms_median'],capacitor_calls=r.get('capacitor_calls',0),
                         elapsed_seconds=r['elapsed_seconds'],unique_ids=r['unique_ids'],
                         skipped_after_stop=r.get('frames_after_stop_not_inspected',0))
    except Exception as e:
        with lock:
            report={'result':{'simulation':True,'stop_requested':True,'faults':[str(e)],'records':[]},'timeline':[]}
            state.update(phase='error',stop_requested=True,faults=[str(e)])

def start_job(source,label):
    global image,evidence_image,clean_image,report
    with lock:
        if state['phase'] in ('loading','running') or live_busy():return None
        run_id=uuid.uuid4().hex
        state.clear();state.update(phase='loading',run_id=run_id,source=label,frame=0,total=0,box_id=None,
             geometry='NO_BOX',latest_sample=None,current_sample=None,records=[],faults=[],stop_requested=None,
             capacitor_calls=0,box_ms=None,capacitor_ms=None,image_version=0)
        image=None;evidence_image=None;clean_image=None;report=None
    Thread(target=worker,args=(source,run_id),daemon=True).start()
    return run_id

class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):
        if self.path.startswith('/api/state') or self.path.startswith('/api/frame'):return
        super().log_message(fmt,*args)
    def respond(self,data,typ='application/json',status=200,headers=None):
        self.send_response(status);self.send_header('Content-Type',typ)
        self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
        for k,v in (headers or {}).items():self.send_header(k,v)
        self.end_headers()
        if data:
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
    def js(self,obj,status=200):self.respond(json.dumps(obj).encode(),'application/json',status)
    def allowed_host(self):
        return self.headers.get('Host','') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
    def stream(self):
        """MJPEG of the newest captured frame; independent of inference speed."""
        s=session
        if s is None:return self.js({'error':'No live session'},404)
        self.send_response(200)
        self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control','no-store');self.end_headers()
        shown=None
        try:
            while True:
                alive=s.thread.is_alive();latest=s.latest
                if latest and latest[0]!=shown:
                    shown=latest[0];buf=s.jpeg()
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n'%len(buf)+buf+b'\r\n')
                if not alive:return
                time.sleep(1/15)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
    def do_GET(self):
        if not self.allowed_host():return self.js({'error':'Local access only'},403)
        p=urlsplit(self.path).path
        if p=='/api/live/state':
            return self.js(session.state() if session else {'phase':'idle'})
        if p=='/api/live/stream':return self.stream()
        static={'/live':('live.html','text/html; charset=utf-8'),'/live.js':('live.js','application/javascript'),'/':('index.html','text/html; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8'),'/app.js':('app.js','application/javascript'),'/preview.jpg':('preview.jpg','image/jpeg')}
        if p in static:
            n,t=static[p];return self.respond((WEB/n).read_bytes(),t)
        if p=='/api/state':
            with lock:obj=json.loads(json.dumps(state))
            return self.js(obj)
        if p=='/api/frame':
            with lock:buf=image
            return self.respond(buf or b'','image/jpeg',200 if buf else 404)
        if p=='/api/evidence-frame':
            with lock:
                buf=clean_image if state.get('phase')=='complete' and state.get('stop_requested') is False and clean_image else evidence_image
            return self.respond(buf or b'','image/jpeg',200 if buf else 404)
        if p=='/api/report':
            with lock:obj=report
            if obj is None:return self.js({'error':'No finished report'},404)
            return self.respond(json.dumps(obj,indent=2).encode(),headers={'Content-Disposition':'attachment; filename="inspection_report.json"'})
        return self.js({'error':'Not found'},404)
    def do_POST(self):
        if not self.allowed_host():return self.js({'error':'Local access only'},403)
        origin=self.headers.get('Origin')
        if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
            return self.js({'error':'Origin not allowed'},403)
        p=urlsplit(self.path).path
        try:length=int(self.headers.get('Content-Length','0'))
        except ValueError:return self.js({'error':'Invalid length'},400)
        if p in ('/api/live/start','/api/live/stop'):
            if not 0<length<=4096 or self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.js({'error':'Invalid request'},400)
            try:
                req=json.loads(self.rfile.read(length))
                if p.endswith('stop'):
                    if session:session.stop()
                    return self.js({'stopping':bool(session)})
                rid=start_live(req)
            except (ValueError,AttributeError,IOError) as e:return self.js({'error':str(e)},400)
            return self.js({'run_id':rid},202) if rid else self.js({'error':'Inspection already running'},409)
        if p=='/api/start':
            if not 0<length<=4096 or self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.js({'error':'Invalid request'},400)
            try:key=json.loads(self.rfile.read(length)).get('source')
            except Exception:return self.js({'error':'Invalid JSON'},400)
            if not isinstance(key,str):return self.js({'error':'Unknown source'},400)
            if key in SAMPLES:source=SAMPLES[key];label=source.name
            else:
                with lock:entry=uploaded.get(key)
                if not entry:return self.js({'error':'Unknown video'},400)
                source,label=entry
            rid=start_job(source,label)
            return self.js({'run_id':rid},202) if rid else self.js({'error':'Inspection already running'},409)
        if p=='/api/upload':
            if not 0<length<=MAX_UPLOAD:return self.js({'error':'Video must be between 1 byte and 150 MB'},413)
            if self.headers.get('Content-Type')!='application/octet-stream':return self.js({'error':'Invalid upload type'},400)
            name=self.headers.get('X-Video-Name','video.mp4')
            name=Path(name.replace('\\','/')).name
            ext=Path(name).suffix.lower()
            if ext not in ('.mp4','.avi','.mov','.mkv','.webm'):return self.js({'error':'Unsupported video extension'},400)
            key=uuid.uuid4().hex;UPLOADS.mkdir(exist_ok=True);path=UPLOADS/(key+ext)
            try:
                with path.open('wb') as f:
                    remaining=length
                    while remaining:
                        buf=self.rfile.read(min(1024*1024,remaining))
                        if not buf:raise ValueError('Incomplete upload')
                        f.write(buf);remaining-=len(buf)
                cap=cv2.VideoCapture(str(path));ok,_=cap.read();cap.release()
                if not ok:raise ValueError('Could not decode video')
            except Exception as e:
                path.unlink(missing_ok=True);return self.js({'error':str(e)},400)
            with lock:uploaded[key]=(path,name)
            return self.js({'source':key,'name':name},201)
        return self.js({'error':'Not found'},404)

def main():
    global THREADS,OCCLUSION
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--no-browser',action='store_true')
    p.add_argument('--occlusion',action='store_true',help='EXPERIMENTAL blue-wire occlusion verification (off by default)')
    a=p.parse_args();THREADS=max(1,a.threads);OCCLUSION=a.occlusion
    if OCCLUSION:
        sys.path.insert(0,str(ROOT/'experiments'))
        import variant_registered
        variant_registered.apply()
        print('EXPERIMENTAL occlusion verification ON. Not production validated.',flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    url=f'http://127.0.0.1:{server.server_port}'
    print(f'Capacitor inspection: {url}\nOffline simulation only. Press Ctrl+C to exit.',flush=True)
    if not a.no_browser:Thread(target=lambda:webbrowser.open(url),daemon=True).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
