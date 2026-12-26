# Trajectory from dashcam uploads with a stamp (speed and/or position text)

Prepared 2026-12-23 for three YouTube clips (BigRigTravels, Roadcamz, Dashcam Diner). The clips themselves have
**not** been processed yet; everything below is a rehearsal on our own drive, where the sensor path is known.

## Steps

| script | does |
|---|---|
| `cfg.py` | per clip: moving-scenery polygon, road patch, stamp boxes, start focal, unit |
| `prep.py` | KLT tracks every 0.1 s, road strip of every frame, stamp crops every 0.2 s, cut check |
| `read.py` | stamp text -> speed, position, clock (OCR) |
| `focal.py` | focal length from the video alone |
| `motion.py` | camera rotation per 0.1 s, direction of travel held fixed |
| `speed.py`, `bev.py` | speed / camera height from the road surface (gradients along the road only, tracked over time) |
| `lag.py` | how late the stamp is: stamped speed slid over the road-surface curves |
| `fuse.py` | rear-axle path; positions also correct slow heading drift and the focal length |
| `sim.py`, `score.py` | rehearsal clip from an own drive, and its score |

## Rehearsal - MEASURED (ours, 2026-12-23, session files `w/final_*.txt`, not kept in git)

Oberer Brand drive, four sections (120, 120, 180, 172 s), re-encoded at 3 Mbit/s. Stamp from the phone's real GPS:
whole mph, 5-decimal position, one update per second, shown 0.6 s late. Reference: sensor trajectory. 2,670 windows of 5 s
(starts 0.2 s apart, so they overlap; no interval is given). Mean errors.

| stamp values used | mean over 5 s | at 5 s | along / across at 5 s | heading at 5 s | speed |
|---|---|---|---|---|---|
| speed + position | 0.44 m | 0.85 m | 0.51 / 0.57 m | 1.0 deg | 0.13 m/s |
| speed only | 0.49 m | 1.01 m | 0.54 / 0.71 m | 1.2 deg | 0.14 m/s |
| position only | 0.51 m | 0.91 m | 0.57 / 0.57 m | 1.0 deg | 0.26 m/s |

Per section, speed + position (a / b / c / d): at 5 s 0.90 / 0.91 / 1.01 / 0.55 m, along 0.49 / 0.65 / 0.55 / 0.34 m,
across 0.66 / 0.53 / 0.70 / 0.37 m. Weights were chosen on a, b and c; **d is the held-out section** (0.30 m mean,
0.55 m at 5 s; it is also an easy one). Turning windows are worse: section b 1.17 m mean, 1.97 m at 5 s.

* Wrong start focal (520 or 780 px instead of 640): the stamped positions bring it to 653 / 660 px (one section).
  From the video alone: 604 px, 90 % interval 474-650 - too wide to rely on without positions.
* Speed-only clips cannot correct heading drift. Section c drifted by about 26 deg in 20 s on
  a bridge at dusk (little scenery besides sky, railing and windscreen reflections; cause not pinned down).
  With positions the same section stays within 2 m rms of the stamped path.
* **Optimistic:** the imitated stamp comes from the same phone GPS that the reference path uses, so errors they share do not show.
* Camera, windscreen and GPS are ours. A truck, other cameras and YouTube's own encoding are untested.

`WORK` stands for the session's work folder. No video, stamp text or coordinates are stored here.
