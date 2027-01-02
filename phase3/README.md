# Temporal evidence fusion (experimental)

    python phase3/demo.py                      # demo page at http://127.0.0.1:8766
    python -m unittest discover phase3         # fusion tests
    python phase3/compare.py                   # old vs fusion on the 12 videos (cached)
    python phase3/combined_check.py            # injected false detection safety check
    python phase3/end_to_end.py                # the demo pipeline over every source
    python phase3/webcam_latency.py            # webcam pipeline timing, live models

## Live webcam

Sources: a local camera (0 to 3) or a phone running the IP Webcam app (type the
address it shows, a local-network http address only). These come from the
live-camera pull request and use its camera opening (DirectShow, MJPG), slow-start
allowance and background-shape filtering in live.py. Its continuous mode is an
option here ("Keep running after an uncertain box"), off by default, so an
uncertain box still stops the simulated conveyor. A box is never passed by it.

Choose "Live Webcam" and a camera number, then Start. Start loads the models and
opens the camera (10 to 16 s on the test laptop). The left picture is the live
camera; the right one is the last frame that was counted, with its circles.
It stops on: any verdict other than PASS, a box that vanishes without a verified
exit, a failed or frozen camera, 1 s of unexamined video, or no verdict within
4 s of exit. A stop stays latched until Start is pressed again.

At most two full views wait for the capacitor model; the stalest is dropped.
On the test laptop (14 videos, one run each, on battery) circles lag a median
1.1 s (maximum 3.1 s) and no decision missed the 4 s deadline. The cost: fewer
frames are counted, so a box in view briefly can fail the 8-frame minimum
(white_50_fast and white_50_jumbled stop, and passed with the earlier five-slot
queue). Details: queue_results.json.

The existing dashboard and verifier are not changed. No hardware is connected.

PASS needs all of: at least 8 full-box frames, exactly 50 confirmed capacitors, no
unresolved extra, the existing verify() passing on the same registered frames,
and a verified box exit. Anything else stops.

## Known limitations

- A false detection that repeats at one spot can make a 49 box look like 50. The
  verifier requirement lowers this but does not remove it (see combined_check.py).
- When a whole row is hidden, registration can slide the grid by one row. In the
  test this under-counts and stops.
- The verifier requirement stops `samples/confirmed_50`, which the original
  pipeline passes (a false stop).
- white_49_jumbled_fast has no usable full-box frame (box detector).
- Dataset videos replay cached model outputs. Other videos run live and slower.
- Thresholds were chosen on this same footage. There is no independent validation.

## Blue-wire data

`python phase3/older_videos.py` runs fusion on the 7 older videos. `python phase3/blue_annotation.py`
built phase3/blue_annotation/ (38 frames to label; see its README). Nothing is labelled or trained yet.
