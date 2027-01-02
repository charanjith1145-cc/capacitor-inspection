"""Standalone experimental capacitor inspection for recorded video; no hardware control."""
from pathlib import Path
import argparse,json,time
from types import SimpleNamespace
import cv2
from auto_box_replay import run

HERE=Path(__file__).resolve().parent
def models(threads=4):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    box=YOLO(str(HERE/'models/box_opening_openvino_model'),task='segment')
    # OpenVINO copy of the same weights: faster on CPU, same counts on both samples.
    caps=YOLO(str(HERE/'models/capacitor_segmenter_openvino_model'),task='segment')
    if 'box_opening' not in box.names.values() or 'capacitor_body' not in caps.names.values():
        raise RuntimeError('Unexpected model classes')
    return box,caps

def inspect(source,box,caps,show=False,verbose=False):
    args=SimpleNamespace(clear_gap=5,track_stride=3,count_stride=6,box_conf=.55,full_conf=.65,box_imgsz=416,cap_imgsz=1280,cap_conf=.6,verbose=verbose)
    t=time.perf_counter()
    result,timeline=run(source,box,caps,args,show)
    result['elapsed_seconds']=round(time.perf_counter()-t,2)
    return {'result':result,'timeline':timeline}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'samples/confirmed_50.mp4',help='Path to a recorded video')
    p.add_argument('--show',action='store_true',help='Display sampled frames and detected candidates')
    p.add_argument('--verbose',action='store_true',help='Print each inspected frame')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',type=Path,default=HERE/'results/latest.json')
    a=p.parse_args()
    if a.threads<1 or not a.source.is_file():p.error('A readable recorded video and positive thread count are required')
    try:
        b,c=models(a.threads)
        print('OFFLINE SIMULATION | Target count: 50 | No conveyor connected',flush=True)
        report=inspect(a.source,b,c,a.show,a.verbose)
    except Exception as e:
        report={'result':{'source':str(a.source),'simulation':True,'stop_requested':True,'faults':[str(e)],'unique_ids':0,'records':[]},'timeline':[]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['result'],indent=2))
    print(f'Report: {a.output.resolve()}')
    return 2 if report['result'].get('faults') else 0
if __name__=='__main__':raise SystemExit(main())
