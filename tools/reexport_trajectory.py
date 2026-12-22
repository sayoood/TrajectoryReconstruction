#!/usr/bin/env python3
"""Re-solve and re-export the trajectory of a finished run, without its video.

    python tools/reexport_trajectory.py --run <dir with trajectory.jsonl, calibration.json,
        report.json> --sensors <Sensor Logger CSV folder> --out <dir> [--t-start S]

For use after a change to the trajectory estimator. Frame list, video timing, camera
calibration and synchronisation are taken from the finished run (none of them depends on
the estimator); the path, speed, steering and validation are recomputed with the current
code, through the same functions pipeline.py uses. The mount offsets come from the run's
own calibration.json.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pipeline as PL                                                     # noqa: E402
from trajlib import diagnose as DG                                        # noqa: E402
from trajlib.io_sensorlogger import load_session                          # noqa: E402
from trajlib.steering import AUDI_A6_ETRON, estimate_steering             # noqa: E402
from trajlib.trajectory import estimate_trajectory                        # noqa: E402
from trajlib.validate import validate                                     # noqa: E402
from trajlib.vehicle_frame import estimate_vehicle_frame                  # noqa: E402

TRAJ_STATS = ("speed_max_ms", "pos_sigma_median_m", "accel_p99_ms2", "yawrate_p99_degs")
TRAJ_CODES = ("ACCEL_UNUSABLE",)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sensors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-start", type=float, default=None,
                    help="the --t-start of the original run, if it had one")
    ap.add_argument("--wheelbase", type=float, default=AUDI_A6_ETRON["wheelbase_m"])
    ap.add_argument("--steering-ratio", type=float, default=AUDI_A6_ETRON["steering_ratio"])
    a = ap.parse_args()

    calib = json.load(open(os.path.join(a.run, "calibration.json")))
    report = json.load(open(os.path.join(a.run, "report.json")))
    par = calib["parameters"]
    L = float(par["mount_longitudinal_m"]["value"])
    W = float(par["lateral_offset_m"]["value"])
    cfg = dict(lever_long=L, lever_lat=W)

    session = load_session(a.sensors)
    vframe = estimate_vehicle_frame(session)
    traj = estimate_trajectory(session, vframe, t_lo=a.t_start, cfg=cfg)
    val = validate(session, vframe, traj, k=5, cfg=cfg, t_lo=a.t_start)
    diag = DG.diagnose_trajectory(traj, val)
    print(val)
    if not diag.ok:
        raise SystemExit(f"REJECTED, nothing written:\n{diag}")
    steer = estimate_steering(traj, {**AUDI_A6_ETRON, "wheelbase_m": a.wheelbase,
                                     "steering_ratio": a.steering_ratio})

    os.makedirs(a.out, exist_ok=True)
    n = 0
    with open(os.path.join(a.run, "trajectory.jsonl")) as fi, \
            open(os.path.join(a.out, "trajectory.jsonl"), "w", encoding="utf-8") as fo:
        for line in fi:
            old = json.loads(line)
            t = old["t"]
            args = SimpleNamespace(t_past=-t[0], t_future=5.0, dt_out=round(t[1] - t[0], 6),
                                   standstill_speed=0.15, t_future_standstill=1.0)
            # t_session_s is rounded to 1 us: < 0.1 mm of path at motorway speed
            rec = PL.trajectory_record(old["frame"], old["pts_s"], old["t_session_s"],
                                       session, traj, steer, args)
            if rec is None:
                raise SystemExit(f"frame {old['frame']} has no trajectory any more")
            fo.write(json.dumps(rec) + "\n")
            n += 1

    now = datetime.now(timezone.utc).isoformat()
    note = "trajectory re-solved and re-exported by tools/reexport_trajectory.py"
    par["trajectory_reference"] = {
        "value": "rear axle", "unit": "-",
        "source": f"state of the filter; GNSS lever arm (L={L:.2f}, W={W:+.2f}) m"}
    par["mount_longitudinal_m"]["note"] = (
        "+forward. Phone position ahead of the vehicle reference point (rear axle), used as "
        "the GNSS lever arm inside the filter. The exported trajectory is the rear axle's "
        "path, not the phone's.")
    calib["trajectory_reexported_utc"] = now
    d = report.setdefault("diagnosis", {})
    new = diag.to_dict()
    st = d.setdefault("stats", {})
    for k in [k for k in st if k.startswith("holdout_") or k in TRAJ_STATS]:
        del st[k]
    st.update(new.get("stats", {}), accel_tier=traj.meta["accel_tier"],
              accel_quality=round(traj.meta["accel_quality"], 3))
    if traj.meta["accel_usable"]:
        d["findings"] = [f for f in d.get("findings", []) if f["code"] not in TRAJ_CODES]
    known = {f["code"] for f in d.get("findings", [])}
    d["findings"] = d.get("findings", []) + [f for f in new.get("findings", [])
                                             if f["code"] not in known]
    if "calibration_set" in report:
        report["calibration_set"] = calib
    report["trajectory_reexport"] = {"utc": now, "note": note}
    for fn, obj in (("calibration.json", calib), ("report.json", report)):
        json.dump(obj, open(os.path.join(a.out, fn), "w", encoding="utf-8"), indent=1, default=str)
    print(f"{n} frames -> {a.out}")


if __name__ == "__main__":
    main()
