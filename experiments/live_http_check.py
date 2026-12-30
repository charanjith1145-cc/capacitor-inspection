"""Smoke test of the live endpoints over HTTP (functional only, not timing)."""
import json,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];base='http://127.0.0.1:8793'
def get(p):return urllib.request.urlopen(base+p,timeout=30)
def post(p,o):return json.load(urllib.request.urlopen(urllib.request.Request(base+p,json.dumps(o).encode(),{'Content-Type':'application/json'}),timeout=60))
p=subprocess.Popen([sys.executable,'dashboard.py','--port','8793','--no-browser'],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(60):
        try:get('/api/state');break
        except Exception:time.sleep(.5)
    assert b'live.js' in get('/live').read();assert b'poll()' in get('/live.js').read()
    post('/api/live/start',{'source':'confirmed_50','speed':1})
    try:post('/api/start',{'source':'confirmed_50'});raise AssertionError('parallel job accepted')
    except urllib.error.HTTPError as e:assert e.code==409
    while not json.load(get('/api/live/state')).get('frame'):time.sleep(.3)
    assert b'--frame' in get('/api/live/stream').read(4000)
    time.sleep(3);post('/api/live/stop',{});time.sleep(4)
    s=json.load(get('/api/live/state'))
    print('operator stop:',s['phase'],s['conveyor'],s['faults'][:1],[r['status'] for r in s['records']])
    assert s['phase']=='complete' and s['stop_requested']
    print('HTTP live check OK')
finally:p.terminate()
