# Focal length of the 1000N recording (2026-12-22)

Result and numbers: `CHANGES.md`, "Focal length of the 1000N recording". Values: `values_1000N.json`.

| script | what it does |
|---|---|
| `prep1000.py`, `mk1000.py` | solve the drive; per-frame paths and render settings |
| `focal2_n.py` | focal from the video alone and from the yaw rate (tracks from `../2026-12-22-focal-2026-11-21/vo_track.py`) |
| `focal_fix.py` | the same with the direction of travel held fixed, with and without radial distortion; explains the old 700 px |
| `farshift.py` | image shift per yaw angle by image column (the method behind the old value; not usable at speed) |
| `foe1000.py` | horizon row and yaw from the direction of travel on straight road (row 540.6 +-0.6; the lane lines and road points give 544-545, which is used) |
| `chain_eval_n.py`, `ce4.py` | road points from `../2026-12-22-focal-2026-11-21/chain.py`: free fit, and old against new camera values |
| `calib_set.py` | calibration file with other camera values, for `tools/verify_overlay.py` |
| `update_camera_files.py` | writes corrected camera values into a finished run's `calibration.json` and `report.json` |

The scripts are kept as run. `WORK` and `REPO` stand for the session's work folder and this repository.
