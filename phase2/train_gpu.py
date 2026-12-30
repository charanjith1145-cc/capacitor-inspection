"""Fine-tune a COPY of the capacitor model on a GPU. Not run automatically.

usage (on the GPU machine, after review): python phase2/train_gpu.py --go
Needs the capacitor_dashboard folder with models/ and phase2/.
"""
import argparse, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--go', action='store_true', help='confirm that training should start')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch', type=int, default=4)
    a = p.parse_args()

    from build_dataset import build          # raises unless every image passed review
    build(HERE / 'annotation', HERE / 'dataset')
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU found. Refusing to train on CPU.')
    if not a.go:
        raise SystemExit('Checks passed. Re-run with --go to start training.')
    from ultralytics import YOLO
    run = HERE / 'runs'
    run.mkdir(exist_ok=True)
    start = run / 'start_copy.pt'
    shutil.copy2(ROOT / 'models/capacitor_segmenter.pt', start)
    model = YOLO(str(start))
    model.train(data=str(HERE / 'dataset/data.yaml'), imgsz=1280, epochs=a.epochs, batch=a.batch, device=0,
                project=str(run), name='capacitor_white', patience=20, seed=0,
                degrees=10, flipud=.5, fliplr=.5, translate=.1, scale=.3, hsv_h=.01, hsv_s=.3, hsv_v=.35,
                mosaic=.2, close_mosaic=10, lr0=.001, optimizer='AdamW', max_det=300)
    print('Best weights are under', run, '- models/capacitor_segmenter.pt was not changed.')
    print('Accept them only after the held-out comparison in benchmark_white/PLAN.md.')


if __name__ == '__main__':
    main()
