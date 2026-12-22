# Handover: validated front-camera pilot, 2026-11-03 1000N (A6 e-tron, Galaxy S24 Ultra)

From the TrajectoryReconstruction session, for the Scenario Flywheel work: one validated
60-second piece of real driving with its ego trajectory and front-camera calibration, as the
reference that any additional (synthesised) camera views must be consistent with.

> **Corrected 2026-12-22.** Files from before this date have a wrong path in turns: the point 5 s
> ahead was off by 0.82 m on average in turns above 20 deg (max 1.00 m). `trajectory.jsonl`,
> `frame_index.csv`, `calibration.json`, `report.json` and `verify_summary.json` were replaced;
> video and sensors are unchanged. Cause and evidence: `CHANGES.md`, 2026-12-22.

> **Camera model corrected 2026-12-22 (later the same day). Views generated with the old one need
> redoing.** Focal length **785 px instead of 700 px**, yaw -8.85 deg instead of -9.6, camera height
> 1.163 m instead of 1.30 m, horizon row 544.5 instead of 544. On straight road the two sets look
> almost alike; in turns the old one drew the path 0.28 m too far to the inside. Replaced:
> `camera.json`, `calibration.json`, `report.json`, `verify_summary.json`. The trajectory does not
> depend on these values. Evidence: `CHANGES.md`, "Focal length of the 1000N recording".

## What it is

| item | value |
|---|---|
| recording | `1000N-2026-11-03_08-08-19-android` (Sensor Logger 1.68, SM-S928B, Europe/Berlin) |
| vehicle | Audi A6 e-tron, wheelbase 2.946 m, body width 1.923 m |
| camera | phone **ultra-wide (0.6x)** lens, stabilisation off, mounted in front of the rear-view mirror |
| piece | session time **150.03 - 210.00 s**, frames **4487 - 6286** (1,800 frames, ~30.002 fps) |
| conditions | rural two-lane road, 22-26 m/s, several right-hand bends, overcast |

The source video is on Drive next to this project:
`G:\Meine Ablage\SayBouBase\raw\Projects\TrajectoryReconstruction\1000N-2026-11-03_08-08-19-android.zip`
→ `Camera/1793693299492.mp4` (3840x2160, H.264). Frame indices below refer to that file
(they are identical in the 1080p transcode used for processing).

## Self-contained package (added 2026-11-29)

Everything needed to use this piece is in this folder; no Drive access needed.

| path | content |
|---|---|
| `video/front_1080p_150-210s.mp4` | the 60 s of front video, 1920x1080, H.264, 1,800 frames. Clip frame `k` = source frame `4487 + k` (checked: first and last clip frames match source frames 4487 and 6286), clip PTS = source PTS - 149.560344 s (exact to 0.001 ms) |
| `sensors/*.csv` | the phone's sensor streams for session time **145-216 s**, unmodified rows in Sensor Logger format (gyroscope, accelerometers, gravity, orientation, magnetometer, compass, barometer, **GPS `Location.csv` as recorded**, light, battery) plus `Metadata.csv`. Microphone streams are left out. Join on `seconds_elapsed` (session seconds) |
| `frame_index.csv` | now also has `clip_frame` and `clip_pts_s` per frame |
| `example_load.py` | loads one frame, its trajectory record and the sensor samples around it, and draws the future path with the pipeline's own camera model: `python example_load.py 900 out.jpg` |

Time for a clip frame: `t_session = 150.030367 + clip_pts_s` (equivalently `0.47 + pts_s`).

## Files

| file | content |
|---|---|
| `trajectory.jsonl` | one record per frame: `frame`, `pts_s`, `t_session_s`, `t_utc`, `speed_ms`, `steer_wheel_deg`, and the ego trajectory over t = -3 ... +5 s at 0.1 s: `t`, `x` (forward, m), `y` (left, m), `yaw` (rad), `v` (m/s), `pos_sigma` (m) |
| `frame_index.csv` | frame → pts, session time, UTC, speed, steering (for quick joins) |
| `camera.json` | **front-camera model to stay consistent with**: intrinsics at 1080p and 4K, mount extrinsics in the vehicle frame, conventions, and the provenance of every value |
| `calibration.json` | the pipeline's own calibration record for this run |
| `report.json` | the pipeline's diagnosis and validation report |
| `verify_summary.json` | lane-line verification of the drawn trajectory |

## Conventions

* **Ego/vehicle frame**: FLU (x forward, y left, z up), origin at the **rear axle** at the frame's
  instant; the trajectory is the rear axle's path (not the phone's).
* **Time**: session seconds since the Sensor Logger epoch. For a frame,
  `t_session = 0.47 s + pts_s` (gyro-synchronised; three frequency bands agree to 35 ms).
* **Camera**: pinhole, principal point at the image centre, OpenCV axes (x right, y down, z forward).
  Camera position in the vehicle frame: (1.75, 0.0, 1.163) m. Rotation: yaw -8.85 deg (camera points
  right of the driving direction), pitch +0.33 deg (horizon row 544.5 at 1080p), roll 0.
  At 4K multiply fx, fy, cx, cy and the horizon row by 2.
* A ground point at forward range X and lateral offset Y from the camera projects to
  `v = v_h + f*h/X`, `u = c_x + f*Y/X` (flat road).

## How good it is (MEASURED on this piece)

* Trajectory (whole 11 min drive, GNSS hold-out, every 5th fix withheld): position RMS 1.02 m,
  speed RMS 0.14 m/s, heading p95 1.41 deg. (Before the 2026-12-22 correction: 1.36 m, 0.27 m/s,
  1.53 deg; the gain also contains the accelerometer fix of 2026-11-22.)
* Projection vs the painted lane lines (`tools/verify_overlay.py` on the clip, 21 straight frames
  with both lines, in three short stretches): path-vs-lane angle median -0.31 deg (p10/p90 -1.19/+0.39);
  ribbon centre inside the lane to 30 m on 21/21 frames, full width on 16/21; prediction vs outcome
  -0.01 / -0.06 m median at 20 / 30 m. This check only sees straight road. The yaw is set on the whole
  drive (155 straight frames: angle -0.01 deg, prediction vs outcome 0.00 / 0.00 m), not on this piece.
* Drawn path in turns, against 2,434 road points followed from near to far (whole drive, 9 turning
  stretches, median speed about 20 km/h): direction error 0.60 deg [0.49, 0.73], no bias to one side;
  with the old camera values 1.49 deg [1.20, 2.03] and 1.43 deg to the inside. The fast, gentle bends of
  this piece cannot tell the two sets apart.

## Caveats: read before using

* **Camera values are measured on the whole drive, then fixed by hand**: focal 785 px from three
  methods (775 to 804 px, so about +-2 %), height 1.163 m from lane-dash motion and road points (the
  product focal x height is what the road shows), yaw and horizon from lane lines.
* The lens model assumes the phone already corrected ultra-wide distortion; residual distortion
  toward the image edges is untested.
* Lateral offset 0 is assumed, longitudinal 1.75 m is estimated from the car's proportions; neither
  was measured with a tape.
* The bottom third of the image is the car's dashboard and bonnet; any generated view should mask it.
* Only 21 of 600 sampled frames are straight enough for the lane metric; most of the piece is bends.
* The overlay video of the full 11 minutes was rendered on 2026-12-22 with these values; it is not in this repository.

Produced by `pipeline.py` (TrajectoryReconstruction repo); the same call with the corrected camera values:

```
--focal-px 785 --cam-yaw -8.85 --cam-roll 0 --horizon-row 544.5 --cam-height 1.163 --lock-height
--lateral-offset 0.0 --lock-lateral --mount-longitudinal 1.75 --vehicle-width 1.923
--render-window 150 210
```
