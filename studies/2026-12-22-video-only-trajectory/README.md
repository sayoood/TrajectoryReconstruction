# Can a trajectory be extracted from video alone? (2026-12-22)

Test on our own Oberer Brand drive (Galaxy S24 Ultra main lens, 1080p, four sections, about 10 min,
median 14-54 km/h), where the sensor trajectory is the reference. The method sees the video and a
simulated whole-km/h speed gauge (from the sensor speed, so gauge errors are NOT tested beyond a
delay); it never sees gyro, accelerometer or GNSS.

Steps: `vo_track.py` (KLT tracks at 10 Hz, 960 px wide) -> `vo_rot.py` (camera rotation per pair,
robust epipolar fit) -> `vo_focal.py` (focal length from the video itself) -> `vo_cmp.py`
(integrate yaw and speed, compare 5 s windows).

| against the corrected reference | all 5,150 windows | turning > 20 deg |
|---|---|---|
| mean position error over 5 s | 0.21 m | 0.23 m |
| position error at 5 s | 0.53 m | 0.58 m |
| heading error at 5 s | 0.9 deg | 1.2 deg |

* Focal length from video alone: 1251 px [1212, 1283] (30 blocks); yaw rate matches the sensors at
  about 1280 px. `vo_dist.py`: radial distortion does not explain the gap to the 1430 px in use.
* A gauge that lags 0.5 s doubles the 5 s error to 1.06 m.
* Without a speed display there is no metric scale; not tested.

The comparison exposed the turn error described in `CHANGES.md` (2026-12-22).
`holdout_old_vs_new.py`, `solve_without_bearing.py` and `bearing_content.py` are the checks behind
that fix.

Applied to a real YouTube video with on-screen gauges: `../2026-12-23-prague-youtube`.

The scripts are kept as run. `WORK` and `REPO` stand for the session's work folder and this repository.
