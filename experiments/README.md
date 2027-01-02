# Blue-wire occlusion experiment (not production validated)

Enable in the dashboard: `the removed dashboard.py --occlusion (see git history)` (off by default).

- variant_occlusion.py   rescue-only filter for wire-covered YOLO masks
- variant_registered.py  adds bounded registration between frames before verify
- harness.py             replay all videos with cached detections (--variant, --out)
- removal_test.py        synthetic missing-capacitor stress test
- heldout.py, sensitivity.py, diagnose.py  analysis
- test_occlusion.py      `python -m unittest discover -s experiments -p "test_*.py"`

Results: baseline.json, registered.json, removal_results.json.
The untouched original is in ../capacitor_dashboard_baseline_backup/.

Known limits: PASS on blue video A is threshold- and anchor-sensitive; only one
blue box with a confirmed-looking full layout reaches counting; box detector
rejects videos B and C; about 3 s extra verification time at decision.
