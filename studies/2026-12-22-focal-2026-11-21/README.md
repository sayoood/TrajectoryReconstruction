# Focal length of the 2026-11-21 recordings (2026-12-22)

Result and numbers: `CHANGES.md`, "Focal length of the 2026-11-21 recordings". Values used for the
overlay videos: `camera_values.json` (1080p; height 1.25 m, 1.996 m ahead of the rear axle).

| script | what it does |
|---|---|
| `vo_track.py`, `focal2.py` | feature tracks; focal from the video alone and from the yaw rate |
| `ground_f.py`, `ground_cmp.py` | focal and height from road flow, with the corrected and the old path |
| `chain.py`, `chain_eval.py`, `chain_lever.py` | road points followed backwards from near to far; drawing error; focal, pivot and body roll left free |
| `lanecheck.py` | run folder for `tools/verify_overlay.py` with new camera values |
| `render_drive.py`, `fastprobe.py` | overlay video from a solved trajectory, in parallel chunks; time stamps from packets (seconds instead of minutes, identical values) |

A first attempt that matched road patches by correlation was discarded: 37 to 50 hits in 260 frames, with
errors as large as random matches in the search window would give.

The scripts are kept as run. `WORK` and `REPO` stand for the session's work folder and this repository.
