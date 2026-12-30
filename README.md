# Capacitor inspection dashboard

Standalone local web dashboard. It uses the existing tested CPU-only
fine-tuned capacitor model and OpenVINO opening model; both are included.
The inspection settings are the successful Windows test settings:
tracking stride 3, count stride 3, 1280px capacitor resolution, unchanged
confidence and three-frame verification. The original Git repo is unchanged.

## Start on Windows

Extract this ZIP into a new directory and open the extracted
`capacitor_dashboard` folder in VS Code. In the terminal run:

```powershell
python dashboard.py
```

The browser opens http://127.0.0.1:8765 automatically. If it does not,
open that address yourself. Alternatively double-click START_DASHBOARD.bat.
If imports fail, run `python -m pip install -r requirements.txt` using
the same Python environment where the previous tests worked.

Choose the confirmed 50 sample or the suspected underfilled sample,
then click Start inspection. Choose Upload video to select another
recording (up to 150 MB). Uploaded videos and JSON reports are saved locally
in uploads/ and results/. Run one inspection at a time. The dashboard
is bound to localhost only. Press Ctrl+C in the terminal to stop it.

Click Count evidence to view a retained annotated count frame. For a completed
PASS, this shows an actually observed clean 50-count frame.
The image shows the newest annotated sampled frame, not continuous
real-time camera footage. Raw/supported counts are frame-level evidence,
not final verified counts. Only the completed PASS has a verified count.
UNCERTAIN and faults request a simulated stop; the remaining video is
decoded but no new boxes are inspected after a stop.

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

Run `python dashboard.py`, open http://127.0.0.1:8765/live. Videos play at
0.5x-2x (webcam optional) while inference runs in separate threads. Code:
live.py, tests: test_live.py, timing runs: experiments/live_test.py.
Known limit: on the i7-7500U live mode inspects too few views, so the confirmed
50 box is usually UNCERTAIN. Use the recorded inspection page for results.
ROI cropping (`"roi": true` in the start request) is faster but changes counts;
not validated. Not production ready.
