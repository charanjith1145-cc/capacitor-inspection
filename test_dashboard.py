"""Integration check using an ephemeral localhost server and actual model replays."""
import json, time, threading, urllib.request, urllib.error
from pathlib import Path
from http.server import ThreadingHTTPServer
from dashboard import Handler
def main():
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    base=f'http://127.0.0.1:{server.server_port}'
    def get(path):return urllib.request.urlopen(base+path,timeout=10)
    def post(path,obj):return urllib.request.urlopen(urllib.request.Request(base+path,data=json.dumps(obj).encode(),headers={'Content-Type':'application/json'}),timeout=10)
    try:
     assert b'Capacitor inspection' in get('/').read()
     assert b'poll()' in get('/app.js').read()
     assert get('/preview.jpg').read()[:2]==b'\xff\xd8'
     results=[]
     for source in ['confirmed_50','suspected_underfilled']:
      rid=json.load(post('/api/start',{'source':source}))['run_id'];print('Started',source,rid,flush=True)
      try:post('/api/start',{'source':source});raise AssertionError('Parallel job accepted')
      except urllib.error.HTTPError as e:assert e.code==409
      deadline=time.monotonic()+240;seen_frame=False
      while time.monotonic()<deadline:
       s=json.load(get('/api/state'))
       if s['image_version']>0 and not seen_frame:
        assert get('/api/frame').read()[:2]==b'\xff\xd8';seen_frame=True
       if s['phase'] in ('complete','error'):break
       time.sleep(.5)
      assert s['phase']=='complete',s
      assert seen_frame
      assert get('/api/evidence-frame').read()[:2]==b'\xff\xd8'
      r=json.load(get('/api/report'))['result']
      assert r['unique_ids']==1
      assert r['stop_requested']==(source!='confirmed_50')
      assert r['records'][0]['status']==('PASS' if source=='confirmed_50' else 'UNCERTAIN')
      results.append(r);print(json.dumps(r),flush=True)
     # Validate the upload route without starting another replay.
     sample=Path('samples/confirmed_50.mp4').read_bytes()
     up=urllib.request.Request(base+'/api/upload',data=sample,headers={'Content-Type':'application/octet-stream','X-Video-Name':'test.mp4'})
     assert json.load(urllib.request.urlopen(up,timeout=15))['name']=='test.mp4'
     Path('dashboard_validation.json').write_text(json.dumps(results,indent=2))
     print('Dashboard integration tests passed',flush=True)
    finally:server.shutdown();server.server_close()

if __name__=="__main__":main()
