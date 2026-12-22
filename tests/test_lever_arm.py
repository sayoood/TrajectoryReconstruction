"""The solved path must be the REAR AXLE's when the phone rides ahead of it.

Until 2026-12-22 the filter assumed the phone itself moves along its heading (it does
not: it swings out at omega*L in a turn) and the export then subtracted the offset. On
straight road both are invisible; in turns the exported path was off by 2 L sin(dpsi/2).
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pipeline import _ego_at
from trajlib.io_sensorlogger import Session
from trajlib.trajectory import estimate_trajectory
from trajlib.validate import holdout_validation

L, W = 2.0, -0.15
LAT0, LON0, R_E = 48.0, 11.0, 6378137.0


class IdentityFrame:
    def to_vehicle(self, v):
        return np.asarray(v, dtype=float)


def _drive(seed=0, noise=0.4):
    """Town driving with 90-degree turns; sensors sit on the phone at (L, W)."""
    rng = np.random.default_rng(seed)
    dt = 0.01
    t = np.arange(0.0, 240.0, dt)
    v = 8.0 + 2.0 * np.sin(2 * np.pi * t / 31.0)
    w = np.zeros_like(t)                              # 90 deg in ~4 s, every 15 s
    for k, t0 in enumerate(np.arange(10.0, 230.0, 15.0)):
        q = (t >= t0) & (t < t0 + 4.0)
        w[q] = (-1) ** (k // 2) * (np.pi / 4) * np.sin(np.pi * (t[q] - t0) / 4.0) ** 2
    psi = 0.3 + np.cumsum(w) * dt
    E, N = np.cumsum(v * np.cos(psi)) * dt, np.cumsum(v * np.sin(psi)) * dt
    pE, pN = E + L * np.cos(psi) - W * np.sin(psi), N + L * np.sin(psi) + W * np.cos(psi)
    vx, vy = v - w * W, w * L
    ax = np.gradient(v, dt) - w ** 2 * L - np.gradient(w, dt) * W
    g = 9.80665
    i = np.arange(0, len(t), 100)
    from trajlib.geo import LocalENU
    enu = LocalENU(LAT0, LON0, 0.0)                   # invert numerically: metres per degree
    j = (enu.forward(LAT0 + 1e-4, LON0)[0, 1] / 1e-4, enu.forward(LAT0, LON0 + 1e-4)[0, 0] / 1e-4)
    gps = pd.DataFrame({
        "seconds_elapsed": t[i],
        "latitude": LAT0 + (pN[i] + rng.normal(0, noise, len(i))) / j[0],
        "longitude": LON0 + (pE[i] + rng.normal(0, noise, len(i))) / j[1],
        "altitude": 0.0,
        "speed": np.hypot(vx, vy)[i] + rng.normal(0, .05, len(i)),
        # the receiver reports the vehicle's heading, not the phone's course (measured)
        "bearing": np.rad2deg(np.pi / 2 - psi[i]) % 360,
        "horizontalAccuracy": 2.0, "speedAccuracy": 0.2, "bearingAccuracy": 3.0})
    n = len(t)
    imu = lambda x, y, z: pd.DataFrame({"seconds_elapsed": t, "x": x, "y": y, "z": z})
    s = Session(path="synthetic", epoch_ms=0, device="test", timezone_name="UTC", sensors={
        "accel": imu(ax + rng.normal(0, .1, n), v * w, np.zeros(n)),
        "total_accel": imu(ax + rng.normal(0, .1, n), v * w, np.full(n, g)),
        "gravity": imu(np.zeros(n), np.zeros(n), np.full(n, g)),
        "gyro": imu(np.zeros(n), np.zeros(n), w + rng.normal(0, .005, n)),
        "gps": gps})
    return s, t, E, N, psi, w


@pytest.fixture(scope="module")
def drive():
    return _drive()


def _path_errors(traj, t, E, N, psi):
    """5 s error of the path as pipeline.py EXPORTS it.

    Through ``_ego_at`` on purpose: the error lived in the export, not in the filter, and
    a test of the filter state alone passes on the broken code too (checked).
    """
    args = SimpleNamespace(t_past=3.0, t_future=5.0, dt_out=0.1, standstill_speed=0.15,
                           t_future_standstill=1.0, mount_longitudinal=L, lateral_offset=W)
    out = []
    for tr in np.arange(20.0, 220.0, 1.0):
        e = _ego_at(traj, tr, args)
        k = int(round(tr / .01)); m = k + np.round(e["t"] / .01).astype(int)
        c, s = np.cos(psi[k]), np.sin(psi[k]); dE, dN = E[m] - E[k], N[m] - N[k]
        out.append((np.hypot(e["x"] - (c * dE + s * dN), e["y"] - (-s * dE + c * dN))[-1],
                    abs(psi[m[-1]] - psi[k])))
    return np.array(out)


def test_path_is_the_rear_axles_through_turns(drive):
    s, t, E, N, psi, w = drive
    traj = estimate_trajectory(s, IdentityFrame(), cfg=dict(lever_long=L, lever_lat=W))
    err = _path_errors(traj, t, E, N, psi)
    turning = err[:, 1] > np.deg2rad(45)
    assert turning.sum() > 30
    assert err[turning, 0].mean() < 0.35, err[turning, 0].mean()     # old export: 2.5 m

    # a rear axle does not move sideways
    q = (np.abs(w) > .2)
    te = t[q]
    c, sn = np.cos(np.interp(te, traj.t, traj.heading)), np.sin(np.interp(te, traj.t, traj.heading))
    vE, vN = (np.interp(te, traj.t, np.gradient(p, traj.t)) for p in (traj.E, traj.N))
    lat = -vE * sn + vN * c
    assert abs(np.sum(lat * w[q]) / np.sum(w[q] ** 2)) < 0.15


def test_phone_position_is_where_gnss_saw_it(drive):
    s, t, E, N, psi, w = drive
    traj = estimate_trajectory(s, IdentityFrame(), cfg=dict(lever_long=L, lever_lat=W))
    pE, pN, _ = traj.phone_at(t[1000:-1000:50])
    off = np.hypot(pE - np.interp(t[1000:-1000:50], traj.t, traj.E),
                   pN - np.interp(t[1000:-1000:50], traj.t, traj.N))
    assert np.allclose(off, np.hypot(L, W))


def test_ignoring_the_lever_arm_misplaces_the_phone(drive):
    """Hold-out position is scored at the phone, so it can see a missing lever arm."""
    s = drive[0]
    rms = lambda d: float(d["position (m)"].split("rms=")[1].split()[0])
    good = rms(holdout_validation(s, IdentityFrame(), k=3, cfg=dict(lever_long=L, lever_lat=W)))
    none = rms(holdout_validation(s, IdentityFrame(), k=3, cfg=dict(lever_long=0.0)))
    assert good < none, (good, none)


def test_a_late_start_begins_where_the_car_is(drive):
    """``--t-start``: seeding from the first fix of the recording left the whole path
    hundreds of metres off, because the outlier gate then rejects every later fix."""
    s, t, E, N, psi, w = drive
    traj = estimate_trajectory(s, IdentityFrame(), t_lo=100.0,
                               cfg=dict(lever_long=L, lever_lat=W))
    assert traj.t[0] >= 100.0
    k = np.round(traj.t / .01).astype(int)
    # truth starts at the origin, the solution at the first fix (the phone, noisy)
    off = np.hypot(traj.E - E[k], traj.N - N[k])
    assert off.max() < 4.0, off.max()
