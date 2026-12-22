"""Write corrected camera values into the calibration.json / report.json of a finished run. Trajectory data is not touched.
usage: update_camera_files.py FOLDER values.json   (values: focal, horizon, yaw, height, and a source text for each)"""
import datetime, json, math, pathlib, sys

folder, v = pathlib.Path(sys.argv[1]), json.load(open(sys.argv[2]))
f, hor, yaw, h = v["focal"], v["horizon"], v["yaw"], v["height"]
pitch = math.degrees(math.atan((hor - 540.0) / f))
now = datetime.datetime.now(datetime.timezone.utc).isoformat()


def full(k):
    old = dict(focal_px=k["K"]["fx"], horizon_row_px=k["horizon_row_px"], yaw_deg=k["extrinsics"]["yaw_deg"],
               height_m=k["extrinsics"]["height_m"])
    k["K"].update(fx=f, fy=f)
    k["extrinsics"].update(yaw_deg=yaw, pitch_deg=pitch, height_m=h)
    k["horizon_row_px"] = hor
    p = k["parameters"]
    p["focal_px"].update(value=f, source=v["focal_source"])
    p["hfov_deg"].update(value=round(2 * math.degrees(math.atan(960.0 / f)), 2), source="derived from focal_px")
    p["yaw_deg"].update(value=yaw, source=v["yaw_source"])
    p["pitch_deg"].update(value=round(pitch, 3), source=v["pitch_source"])
    if "height_source" in v:
        p["height_m"].update(value=h, source=v["height_source"])
    k["camera_corrected"] = dict(utc=now, previous=old, note=v["note"])
    return k


p = folder / "calibration.json"
k = full(json.loads(p.read_text()))
p.write_text(json.dumps(k, indent=1))
p = folder / "report.json"
r = json.loads(p.read_text())
full(r["calibration_set"])
r["calibration_set"]["camera_corrected"]["utc"] = now
r["calibration"].update(fx=f, fy=f, yaw_deg=yaw, pitch_deg=pitch, height_m=h)
r["camera_corrected"] = dict(utc=now, note="camera values in calibration_set and calibration replaced; see there")
p.write_text(json.dumps(r, indent=1))
print(folder.name, "f", f, "yaw", yaw, "pitch %.3f" % pitch, "horizon", hor, "height", h)
