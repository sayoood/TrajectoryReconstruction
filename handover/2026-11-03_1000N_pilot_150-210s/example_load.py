#!/usr/bin/env python3
"""Load one frame of the pilot with its trajectory and the sensor samples around it,
and draw the future path into the image -- the minimal end-to-end use of this package.

    python example_load.py [clip_frame] [out.jpg]        (default: frame 900, example_frame.jpg)

Needs numpy, opencv-python, pandas. Data comes from this folder; the camera model from
trajlib/camera.py in this repository (so the drawing matches the pipeline's renders).
"""
import json
import pathlib
import sys

import cv2
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
k = int(sys.argv[1]) if len(sys.argv) > 1 else 900
out = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "example_frame.jpg")

# 1. frame <-> time: frame_index.csv maps the clip frame to the source frame and session time
idx = pd.read_csv(HERE / "frame_index.csv").set_index("clip_frame")
row = idx.loc[k]
t = float(row.t_session_s)
print(f"clip frame {k} = source frame {int(row.frame)}, session time {t:.3f} s, "
      f"speed {row.speed_ms:.2f} m/s, steering {row.steer_wheel_deg:+.1f} deg")

# 2. the image (read sequentially: exact on any player, no seeking assumptions)
cap = cv2.VideoCapture(str(HERE / "video" / "front_1080p_150-210s.mp4"))
for _ in range(k + 1):
    ok, img = cap.read()
assert ok, "could not read the frame"

# 3. the trajectory record of that frame (rear-axle path, vehicle frame x fwd / y left, metres)
rec = next(r for r in map(json.loads, open(HERE / "trajectory.jsonl")) if r["frame"] == int(row.frame))
tt, x, y = (np.asarray(rec[c], float) for c in ("t", "x", "y"))

# 4. sensors around that instant (same session clock: column seconds_elapsed)
gyr = pd.read_csv(HERE / "sensors" / "Gyroscope.csv")
gps = pd.read_csv(HERE / "sensors" / "Location.csv")
near = gyr[(gyr.seconds_elapsed - t).abs() < 0.05]
fix = gps.iloc[(gps.seconds_elapsed - t).abs().argmin()]
print(f"{len(near)} gyro samples within 50 ms; nearest GPS fix {fix.seconds_elapsed - t:+.2f} s away: "
      f"{fix.latitude:.6f}, {fix.longitude:.6f}, {fix.speed:.2f} m/s")

# 5. project the future path with camera.json (1080p), using the pipeline's own camera model
sys.path.insert(0, str(HERE.parents[1]))            # repository root, for trajlib
from trajlib.camera import CameraModel               # noqa: E402
cam = json.load(open(HERE / "camera.json"))
K, e = cam["resolutions"]["1920x1080"], cam["extrinsics_vehicle_FLU"]
model = CameraModel(width=1920, height=1080, fx=K["fx"], fy=K["fy"], cx=K["cx"], cy=K["cy"],
                    height_m=e["height_m"], lateral_m=e["lateral_offset_m"],
                    longitudinal_m=e["longitudinal_from_rear_axle_m"],
                    yaw=np.deg2rad(e["yaw_deg"]), pitch=np.deg2rad(e["pitch_deg"]),
                    roll=np.deg2rad(e["roll_deg"]))
fut = tt >= 0
pts = np.c_[x[fut], y[fut], np.zeros(fut.sum())]       # ground points, rear-axle frame
pts = pts[np.hypot(pts[:, 0] - model.longitudinal_m, pts[:, 1]) > 6.0]
uv, ok = model.project(pts)
u, v = uv[ok, 0], uv[ok, 1]
cv2.polylines(img, [np.c_[u, v].astype(np.int32).reshape(-1, 1, 2)], False, (0, 255, 0), 4)
cv2.imwrite(out, img)
print("wrote", out)
