"""Drive the real dashboard over HTTP, with and without --occlusion."""
import json,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def call(url,data=None,typ='application/json',extra=None):
    h={'Content-Type':typ,**(extra or {})} if data is not None else {}
    return urllib.request.urlopen(urllib.request.Request(url,data=data,headers=h),timeout=30).read()
for flag,port in (([],8791),(['--occlusion'],8792)):
    p=subprocess.Popen([sys.executable,str(ROOT/'dashboard.py'),'--port',str(port),'--no-browser',*flag],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    base=f'http://127.0.0.1:{port}'
    try:
        for _ in range(60):
            try:call(base+'/api/state');break
            except Exception:time.sleep(.5)
        video=(ROOT/'uploads/07525fe030e14800af23c94ba22f5173.mp4').read_bytes()
        key=json.loads(call(base+'/api/upload',video,'application/octet-stream',{'X-Video-Name':'blue_full_A.mp4'}))['source']
        for src in ('confirmed_50','suspected_underfilled',key):
            call(base+'/api/start',json.dumps({'source':src}).encode())
            while True:
                s=json.loads(call(base+'/api/state'))
                if s['phase'] in ('complete','error'):break
                time.sleep(1)
            r=json.loads(call(base+'/api/report'))['result']
            print(flag or ['default'],r.get('source','')[:24],s['phase'],r['records'][0]['status'],'stop',r['stop_requested'],'ids',r['unique_ids'],'seconds',r['elapsed_seconds'],flush=True)
        (ROOT/'uploads'/f'{key}.mp4').unlink()
    finally:p.terminate()
