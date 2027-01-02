# Capacitor inspection dashboard

Standalone local web dashboard. It uses the existing tested CPU-only
fine-tuned capacitor model and OpenVINO opening model; both are included.
The inspection settings are the successful Windows test settings:
tracking stride 3, count stride 3, 1280px capacitor resolution, unchanged
confidence and three-frame verification. The original Git repo is unchanged.

## Start on Windows

Open the `capacitor_dashboard` folder in VS Code. In the terminal run:

```powershell
python phase3\demo.py
```

The browser opens http://127.0.0.1:8766 automatically. If it does not,
open that address yourself. Alternatively double-click START_DASHBOARD.bat.
If imports fail, run `python -m pip install -r requirements.txt`.

Choose a source (recorded videos, two-box sequences or Live Webcam), then
click Start. Press Ctrl+C in the terminal to stop it. The dashboard is bound
to localhost only. See phase3/README.md for what it shows and its limits.
The earlier single-page dashboard (`dashboard.py`) was removed; it is still in
git history and in ../capacitor_dashboard_baseline_backup.

## Limitations

Offline recorded-video prototype only. No PLC, live camera or real conveyor
control. No production accuracy or real-time speed guarantee. Blue-wire
counting remains imperfect; the underfilled count is a visual estimate,
not physically verified. The dashboard does not modify the models or
verification logic. Its callback only displays processed frame evidence.

Tested with Python 3.12, ultralytics 8.4.265, torch CPU 2.16.0, OpenVINO
2026.5.1, OpenCV 5.1.0 on Linux. The user's prior Windows tests used
slightly different library versions.

## Live conveyor simulation (experimental)

live.py provides the asynchronous capture/tracking/inspection threads that the
Live Webcam option in phase3/demo.py uses. Tests: test_live.py, timing runs:
experiments/live_test.py. Not production ready.
