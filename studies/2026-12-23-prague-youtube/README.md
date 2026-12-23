# Trajectories from a YouTube driving video (2026-12-23)

The video-only method of `../2026-12-22-video-only-trajectory` applied to four excerpts of "Tesla's New FSD vs the
Hardest City in Europe" (robot*irl). Rotation comes from the image through the windscreen, speed from the
on-screen speedometer. There is no GPS or other reference for this video. This folder holds scripts and
numbers only, no footage and no trajectories.

| clip (seconds in the video) | length | turned left / right | path from image vs path with G-gauge rotation, over 5 s: mean / end / largest |
|---|---|---|---|
| chicane (336-350) | 14 s, 111 m | 73 / 11 deg | 0.08 / 0.19 / 0.46 m |
| archway (1226-1261) | 33 s, 144 m | 28 / 88 deg | 0.09 / 0.27 / 0.66 m |
| castle (1498-1553) | 50 s, 406 m | 28 / 6 deg | 0.10 / 0.27 / 1.12 m |
| firetrucks (1598-1635) | 36 s, 274 m | 47 / 59 deg | 0.08 / 0.23 / 0.59 m |

Both paths use the same speed, so a wrong speedometer would not show here.

## Camera (960x480 excerpts), one set for all four clips

The car interior sits within 0.3 px and 0.13 % scale in all clips, so they share one calibration.

| value | used | evidence |
|---|---|---|
| focal length | 355 px, radial term k1 = -0.02 | image alone 331 [324, 337] with k1 = 0 and 382 [369, 393] with k1 = -0.04; against the G gauge 353-373, single clips 352-371. About +-5 % |
| direction of travel | column 478.8, row 167.4 | straight road, castle and firetrucks |
| camera height | 1.48 m | road texture: castle 1.5-1.7 m, firetrucks 1.2-1.6 m; horizon row there agrees with the direction of travel |
| ahead of the rear axle | 1.1 m | estimated, not measured |

The G gauge helped to choose the focal length, so it confirms the shape of the turns, not fully independently
their size. +-5 % focal length moves the end of a clip by 3.5 to 8.4 m.

## Gauges

* Speed: needle angle, 2 deg per km/h, zero at 130 deg (image angle, clockwise). It runs about 5 frames behind the image.
* G: dot position, 0.0108 g per pixel, right = left turn, down = accelerating. In strong acceleration the dot is
  hidden behind the digits; those frames are left out (`hidden` in `joint.py`). Read as it stands, it gives nonsense there.
* Yaw rate = lateral G / speed. Correlation with the image 0.998-0.999, ratio 0.96-1.09.

## Running it

Work folder with `src/{chicane,castle,archway,firetrucks}.mp4` and empty folders `w`, `f`, `out2`; run there, in this order:

| script | what it does |
|---|---|
| `prep.py CLIP` | point tracks, gauge readings, check for cuts (run for every clip) |
| `same_camera.py` | is the camera in the same place in all clips |
| `joint.py`, `focal.py` | direction of travel; focal length from all turns |
| `rotation.py` | yaw rate per clip, G gauge against braking and turning |
| `ground.py CLIP FIRST LAST STEP` | camera height and horizon from the road surface |
| `solve.py` | trajectories as CSV, comparison with the G gauge |
| `overlay.py still\|video CLIP` | test frames or the overlay video |

Other excerpts of the same video work as they are, as long as the camera and the gauges stay in place and the
excerpt runs in real time (parts of the video are sped up; the clock at the bottom left shows it).
Gauge positions, windscreen outline and camera values are fixed numbers for this video.
