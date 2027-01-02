"""EXPERIMENTAL demo: temporal evidence fusion. Simulation only, no hardware.

    python phase3/demo.py            then open http://127.0.0.1:8766

Every processed frame is drawn with its own overlay, so circles line up with the
picture. Dataset videos replay cached model outputs (shown on screen); other
videos run live inference and play slower. 'Live Webcam' counts from a camera
asynchronously (see webcam.py).
"""
import base64, json, pickle, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE)] + [str(ROOT / p) for p in ('phase2', '', 'experiments')]
import harness, boxfix, inspect_video, webcam
import auto_box_replay as A
from evidence import extract, dedup
from fusion import BoxMemory, project

WEBCAM, PHONE = 'Live Webcam', 'Phone Camera (IP Webcam app)'
GREEN, YELLOW, ORANGE = (60, 220, 60), (0, 235, 255), (0, 140, 255)


class Lifecycle(A.Lifecycle):
    """Existing box tracking; the verdict comes from the capacitor memory."""
    def __init__(self):
        super().__init__(5)
        self.memory = {}

    def final(self, frame, why):
        t = self.track
        if not t or t.result is not None:
            return
        m = self.memory.get(t.id) or BoxMemory()
        status, reason = m.verdict()
        if t.ambiguous:
            status, reason = 'UNCERTAIN', 'box identity ambiguous'
        elif not t.exit_seen:
            status, reason = 'UNCERTAIN', 'box exit not verified'
        t.result = dict(box_id=t.id, status=status, reason=reason, confirmed=len(m.confirmed()),
                        frames=m.frames, stop_requested=status != 'PASS')
        self.records.append(t.result)


def videos():
    d = {p.stem: [p] for p in sorted((ROOT / 'datasets').glob('*.mp4'))}
    d['two boxes: 50_arranged then 50_fast'] = d['white_50_arranged'] + d['white_50_fast']
    d['two boxes: 50_arranged then 49_arranged'] = d['white_50_arranged'] + d['white_49_arranged']
    d.update({p.stem: [p] for p in sorted((ROOT / 'samples').glob('*.mp4'))})
    return d


def models_for(path):
    """Cached outputs for dataset videos (read only here: never saved), else live models."""
    harness.CACHE = ROOT / 'benchmark_white' / 'cache'
    box, cap = harness.load_models()
    for m, name in ((box, f'{path.stem}_rot_box.pkl'), (cap, f'{path.stem}_cap.pkl')):
        f = harness.CACHE / name
        m.path, m.data = f, pickle.loads(f.read_bytes()) if f.exists() else {}
    return box, cap


def draw(im, H, memory, assigned, dets):
    back = np.linalg.inv(H)
    scale = 1 / np.linalg.norm(project(back, [[500, 250], [501, 250]])[1] - project(back, [[500, 250]])[0])
    for t, d in zip(assigned, dets):
        colour = GREEN if t is not None and t['confirmed'] and d[3] else ORANGE
        cv2.circle(im, (round(d[0]), round(d[1])), round(d[2]), colour, 2)
    hidden = memory.retained()
    if hidden:
        r = round(memory.radius / scale)
        for x, y in project(back, [t['pos'] for t in hidden]):
            cv2.circle(im, (round(float(x)), round(float(y))), r, YELLOW, 2)


def inspect(paths, on_frame, stop, pace=True):
    """Process every 3rd frame; on_frame(image, state). Stops at the first stop request."""
    life, frame, records = Lifecycle(), 0, []
    for path in paths:
        box, cap = models_for(path)
        known = len(box.data) + len(cap.data)
        video = cv2.VideoCapture(str(path))
        fps = video.get(cv2.CAP_PROP_FPS)
        start, first = time.monotonic(), frame
        while not stop.is_set():
            ok, im = video.read()
            if not ok:
                break
            frame += 1
            if (frame - 1) % 3:
                continue
            found = boxfix.openings(box, im)
            track = life.update(frame, found, im.shape)
            current = None
            if track and found and track.result is None:
                o = found[0]
                if o.full and not track.ambiguous:
                    memory = life.memory.setdefault(track.id, BoxMemory())   # new box, empty memory
                    wide = (o.quad.mean(0) + (o.quad - o.quad.mean(0)) * 1.035).astype(np.float32)
                    cs = dedup(extract(cap, im, wide, 1280, .6), strict=True)[0]
                    dets = [(c.x, c.y, c.r, c.supported) for c in cs]
                    assigned = memory.add(o.quad, dets, frame / fps)
                    current = sum(d[3] for d in dets)
                    draw(im, memory.H, memory, assigned, dets)
            box_id = track.id if track else None
            m = life.memory.get(box_id)
            on_frame(im, dict(
                box_id=box_id, current=current, confirmed=len(m.confirmed()) if m else 0,
                retained=len(m.retained()) if m and current is not None else None,
                conveyor='STOP' if life.stopped else 'RUNNING', record=life.records[-1] if life.records else None,
                detections='cached replay' if len(box.data) + len(cap.data) == known else 'live inference'))
            if life.stopped:
                return life.records
            if pace:
                stop.wait(max(0, (frame - first) / fps - (time.monotonic() - start)))
    if not stop.is_set():
        life.finish(frame)
        on_frame(im, dict(box_id=None, current=None, confirmed=0, retained=None,
                          conveyor='STOP' if life.stopped else 'ENDED',
                          record=life.records[-1] if life.records else None, detections='-'))
    return life.records


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Capacitor inspection demo</title>
<style>
body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:#0f1720;color:#eef;display:flex;flex-wrap:wrap;gap:20px;padding:16px}
img{max-height:92vh;max-width:100%;background:#000;border-radius:8px}
figure{margin:0;flex:2;min-width:320px}figcaption{color:#9ab;font-size:13px;margin-bottom:4px}[hidden]{display:none!important}
aside{min-width:280px;flex:1;max-width:420px}
.card{background:#1b2733;border-radius:8px;padding:10px 16px;margin-bottom:10px}
.card span{color:#9ab;font-size:13px}.card b{display:block;font-size:34px}
select,button{font-size:15px;padding:8px;border-radius:6px}
.dot{display:inline-block;width:11px;height:11px;border-radius:50%;border:2px solid;margin:0 5px 0 10px}
small{color:#9ab}
</style>
<figure><figcaption id="feedcap">Video feed</figcaption><img id="feed" alt="video feed"></figure>
<figure id="analysedbox" hidden><figcaption id="analysedcap"></figcaption><img id="analysed" alt="counted frame" hidden></figure>
<aside>
<p><select id="source"></select> <input id="url" type="text" placeholder="192.168.1.5:8080" aria-label="Phone address" hidden> <select id="camera" hidden><option value="0">Camera 0</option><option value="1">Camera 1</option><option value="2">Camera 2</option><option value="3">Camera 3</option></select> <button id="start">Start</button> <button id="stop">Stop</button></p>
<label id="contbox" hidden><input type="checkbox" id="cont"> Keep running after an uncertain box (camera only)</label>
<div id="status" class="card" hidden><span>Camera view</span><b id="statustext" style="font-size:18px"></b></div>
<div class="card"><span>Conveyor (simulated)</span><b id="conveyor">IDLE</b><small id="why"></small></div>
<div class="card"><span>Box ID</span><b id="box_id">-</b></div>
<div class="card"><span>Current frame count</span><b id="current">-</b></div>
<div class="card"><span>Accumulated confirmed count</span><b id="confirmed">-</b></div>
<div class="card"><span>Retained (hidden just now)</span><b id="retained">-</b></div>
<p><i class="dot" style="color:#3cdc3c"></i>detected <i class="dot" style="color:#ffeb00"></i>retained <i class="dot" style="color:#ff8c00"></i>uncertain</p>
<small>Experimental demonstration. No conveyor connected. <span id="detections"></span> <span id="timing"></span></small>
</aside>
<script>
const $=id=>document.getElementById(id);let seq=-1;
fetch('/api/sources').then(r=>r.json()).then(l=>{for(const n of l){const o=document.createElement('option');o.textContent=n;$('source').append(o)}});
$('source').onchange=()=>{const v=$('source').value;$('camera').hidden=v!=='Live Webcam';$('url').hidden=!v.startsWith('Phone');$('contbox').hidden=!(v==='Live Webcam'||v.startsWith('Phone'))};
const send=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
$('stop').onclick=()=>send('/api/stop',{});
$('start').onclick=()=>{seq=-1;send('/api/start',{source:$('source').value,camera:+$('camera').value,url:$('url').value,continuous:$('cont').checked})};
async function poll(){
 try{const s=await (await fetch('/api/state?since='+seq)).json();
  if(s.seq!==undefined&&s.seq!==seq){seq=s.seq;if(s.image)$('feed').src='data:image/jpeg;base64,'+s.image;
   for(const k of ['box_id','current','confirmed','retained'])$(k).textContent=s[k]??'-';
   $('conveyor').textContent=s.conveyor;$('conveyor').style.color=s.conveyor==='STOP'?'#ff6b6b':'#6ee7a0';
   $('why').textContent=s.record?'Box '+s.record.box_id+': '+s.record.status+' - '+s.record.reason:'';
   $('detections').textContent='Detections: '+s.detections+'.';
   const live=s.timing!==undefined;$('status').hidden=!live;if(live){$('statustext').textContent=s.status||'';$('statustext').style.color={ok:'#6ee7a0',warn:'#ffb454',bad:'#ff6b6b'}[s.level]||'#9ab'}
   $('analysedbox').hidden=!live;$('analysed').hidden=!s.analysed;
   $('feedcap').textContent=live?'Live camera (no overlay)':'Video feed';
   const t=s.timing||{};if(s.analysed)$('analysed').src='data:image/jpeg;base64,'+s.analysed;
   $('analysedcap').textContent=s.analysed?'Last counted frame, '+t.overlay_age_s+' s old':'No counted frame yet for this box';
   $('timing').textContent=live?'Camera '+t.camera_fps+' fps, box model '+(t.box_ms??'-')+' ms, capacitor model '+(t.capacitor_ms??'-')+' ms, frame to overlay '+(t.frame_to_overlay_ms??'-')+' ms.':'';}
 }catch(e){}
 setTimeout(poll,90);
}
poll();
</script>"""

lock = threading.Lock()
current = dict(seq=0)
job = dict(thread=None, stop=threading.Event())
loaded = []                 # live models, loaded on first webcam start
SHADOW = [False]            # --shadow: log the extra verification checks (phase3/shadow_log); never changes a verdict


def jpeg(im):
    if im.shape[1] > 960:
        im = cv2.resize(im, (960, round(im.shape[0] * 960 / im.shape[1])))
    return base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()


def publish(im, state):
    image = jpeg(im)
    with lock:
        keep = current['seq']
        current.clear()
        current.update(state, seq=keep + 1, image=image)


def watch(source, stop, continuous=False):
    """Run one webcam session and publish it about ten times a second."""
    if not loaded:
        publish(np.zeros((360, 640, 3), np.uint8), dict(conveyor='STARTING', detections='loading models'))
        loaded.extend(inspect_video.models(4))
    boxfix.apply()                          # same box corrections as the recorded path
    session = webcam.Session(source, *loaded, draw=draw, continuous=continuous, shadow=SHADOW[0])
    session.start()
    blank, asked = np.zeros((360, 640, 3), np.uint8), False
    while True:
        done = session.phase == 'complete'
        if stop.is_set() and not asked:
            session.stop()
            asked = True
        fields, latest, counted = session.snapshot()
        publish(blank if latest is None else latest,
                dict(fields, analysed=None if counted is None else jpeg(counted)))
        if done:
            break
        time.sleep(.1)
    source.released.wait(3)
    return session


def halt():
    job['stop'].set()
    if job['thread']:
        job['thread'].join()


def start(name, camera=0, url='', continuous=False):
    if name == WEBCAM:
        if camera not in (0, 1, 2, 3):
            raise ValueError('camera')
        source = webcam.Camera(camera)
    elif name == PHONE:
        source = webcam.Camera(webcam.phone_url(url))
    else:
        paths = videos()[name]
    halt()
    job['stop'] = threading.Event()

    def work(stop=job['stop']):
        try:
            if name in (WEBCAM, PHONE):
                watch(source, stop, bool(continuous))
            else:
                inspect(paths, publish, stop)
        except Exception as e:
            with lock:
                current.update(seq=current['seq'] + 1, conveyor='STOP', detections='-',
                               record=dict(box_id='-', status='UNCERTAIN', reason=f'fault: {e}'))
    job['thread'] = threading.Thread(target=work, daemon=True)
    job['thread'].start()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, data, kind='application/json', status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return self.headers.get('Host', '').split(':')[0] in ('127.0.0.1', 'localhost')

    def do_GET(self):
        if not self.local():
            return self.send(b'{}', status=403)
        path, _, query = self.path.partition('?')
        if path == '/':
            return self.send(PAGE.encode(), 'text/html; charset=utf-8')
        if path == '/api/sources':
            return self.send(json.dumps(list(videos()) + [WEBCAM, PHONE]).encode())
        if path == '/api/state':
            with lock:
                same = query == f"since={current['seq']}"
                return self.send(json.dumps(dict(seq=current['seq']) if same else current).encode())
        self.send(b'{}', status=404)

    def do_POST(self):
        origin = self.headers.get('Origin', '')
        if not self.local() or (origin and origin.split('//')[-1].split(':')[0] not in ('127.0.0.1', 'localhost')) \
                or self.headers.get('Content-Type') != 'application/json' or self.path not in ('/api/start', '/api/stop'):
            return self.send(b'{}', status=403)
        try:
            body = json.loads(self.rfile.read(min(4096, int(self.headers['Content-Length']))))
            if self.path == '/api/stop':
                halt()
                with lock:
                    if current.get('conveyor') == 'RUNNING':     # recorded video
                        current.update(seq=current['seq'] + 1, conveyor='STOP',
                                       record=dict(box_id=current.get('box_id') or '-', status='STOP', reason='stopped by operator'))
            else:
                start(body['source'], body.get('camera', 0), body.get('url', ''), body.get('continuous', False))
        except (KeyError, ValueError, TypeError):
            return self.send(b'{}', status=400)
        self.send(b'{}', status=202)


if __name__ == '__main__':
    SHADOW[0] = '--shadow' in sys.argv
    numbers = [a for a in sys.argv[1:] if a.isdigit()]
    port = int(numbers[0]) if numbers else 8766
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    url = f'http://127.0.0.1:{port}'
    print(f'Experimental demo: {url}  (Ctrl+C to exit)' + ('  [shadow verification logging ON]' if SHADOW[0] else ''), flush=True)
    if not numbers:
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
