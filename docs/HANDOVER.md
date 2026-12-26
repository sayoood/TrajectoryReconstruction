# Handover: Tanit trajectory pipeline and TanitDB

Written 26 December 2026 for the local agent who takes over. Owner and decision maker: Sayed ("the PI" below).

**Your mission.** Turn a set of working research scripts into one production pipeline that takes driving recordings
(our own phone recordings and approved YouTube dashcam videos), extracts the car's path, and publishes every
measurement as a checked package in a database, **TanitDB**, with a search page and a dashboard. A daily job keeps it
up to date without anyone watching.

**For every measurement you deliver five things:** the trajectory, a calibration file, a quality estimate, an evidence
video with the path drawn into the picture, and a short description.

How to read numbers here: **MEASURED** = we measured it and the script is in the repo. **ESTIMATE** = calculated from
assumptions. **PROPOSAL** = a starting value you must confirm or change with data. Do not turn a proposal into a fact by
repeating it.

---

## Contents

* 1. First day
* 2. Rules that do not bend
* 3. Where things stand
* 4. Input folders
* 5. Cleaning up
* 6. Target structure
* 7. Pipeline A: own recordings
* 8. Pipeline B: videos with a stamp or gauge
* 9. The measurement package
* 10. Quality
* 11. TanitDB
* 12. The dashboard
* 13. The daily job
* 14. Mistakes already made. Do not repeat them
* 15. Work plan
* 16. Decisions for the PI
* Appendix A: reference numbers
* Appendix B: where to find what

---

## 1. First day

1. Read this file, then `CHANGES.md`, `AUDIT.md` and `docs/CALIBRATION_RETRACTIONS.md` in the repo. They explain why the
   code is the way it is. Section 14 here is the short version.
2. Clone `sayoood/TrajectoryReconstruction`, install `requirements.txt` plus ffmpeg 6.1 or newer, run `python -m pytest -q`.
   Expected: 171 tests pass.
3. Write down the machine: operating system, processor cores, graphics card, free disk space, how Google Drive is reached
   (mounted folder or API). Section 12 needs this. Put it in `docs/MACHINE.md`.
4. Reproduce one known result before changing anything: solve the Oberer Brand recording of 2026-11-21 and compare with
   the reference numbers in Appendix A. If they differ, stop and find out why.
5. Then work through the phases in section 15, in order. Each phase ends with a check that can fail.

## 2. Rules that do not bend

| rule | why |
|---|---|
| **Secrets.** `Keys.txt` is read in place at run time and passed on as an environment variable. Never copy it, print it, log it, write it into a command line, or commit it. | Both GitHub repositories are **public**. |
| **Location privacy.** Raw recordings show homes, faces, number plates and exact GPS tracks. No footage, no coordinates and no list of recordings goes into a public repository. | The recordings belong to real people's daily routes. |
| **Input folders are read-only.** The pipeline never renames, moves or deletes anything in them. | They are the only copy of the raw data, and some files belong to another person. |
| **Rights gate for YouTube.** Only download from a channel whose row in `youtube_channels.csv` says `permission`, `licence` or `own`, with the evidence filled in and approved by the PI. If YouTube shows a robot check or blocks a request, stop and report. Do not work around it, rotate addresses or use someone's login. | YouTube's terms do not allow downloading without permission. The PI decides per channel; the code enforces it. |
| **No silent results.** A measurement that fails a gate is marked `needs_review` or `rejected` with the reason. It is never published with a note in a log file. | The worst failure we had was a smooth, plausible, wrong path. |
| **A number needs its source.** Every value in a calibration or quality file carries how it was obtained and its uncertainty. A default is labelled as a default. | Wrong defaults travelled through four modules because they looked like constants. |
| **TanitAD repository:** never commit to `main`, never edit `Project Steering/Mission Plan.md`; its `CLAUDE.md` applies there. | House rules of that project. |

## 3. Where things stand

| item | state |
|---|---|
| Path from phone sensors (GPS, gyro, accelerometer) | Works. 9 recordings solved so far, 171 tests |
| Drawing the path into the video | Works, with per-recording camera values |
| Path from video plus on-screen speed gauge | Works on four Prague clips from YouTube (14-50 s each); no independent reference there |
| Path from video plus dashcam stamp (speed and/or position text) | Works in a rehearsal on our own drive. **No clip from these channels has been processed yet** |
| New recordings waiting | **32 of 36** in the `Data` folder, 6.1 hours |
| YouTube list | 2,217 videos in 21 groups, about 2,050 usable hours (ESTIMATE), rights not cleared for any of them |
| Database, search, dashboard, daily job | Do not exist |

### Accuracy so far (MEASURED)

**Own recordings**, every fifth GPS fix hidden and predicted:

| recording | position error (RMS) | speed error (RMS) | heading error (95 %) |
|---|---|---|---|
| Oberer Brand, day | 0.76 m | 0.19 m/s | 1.28 deg |
| Am Westpark, night | 0.87 m | 0.28 m/s | 1.62 deg |
| 2026-11-21 19:37, night | 1.91 m | 0.44 m/s | 4.25 deg |

**Video plus stamp**, rehearsal on four sections of Oberer Brand (about 10 minutes, 2,670 overlapping 5-second windows),
compared with the sensor path:

| stamp shows | average over 5 s | after 5 s | heading after 5 s |
|---|---|---|---|
| speed and position | 0.44 m | 0.85 m | 1.0 deg |
| speed only | 0.49 m | 1.01 m | 1.2 deg |
| position only | 0.51 m | 0.91 m | 1.0 deg |

Treat the second table as optimistic. The imitated stamp was made from the same phone GPS that the reference path uses, so
errors they share are invisible. Three of the four sections were used for tuning. Turns are worse, up to 2 m after 5 s.

## 4. Input folders

Two folders on the PI's Google Drive: **`Data`** (our own recordings, main input) and **`Data_YouTube`** (new, approved
downloads as `<channel>/<video id>.mp4` with a `<video id>.json`). Links and the list of recordings are in the private copy
of this handover on Drive, because this repository is public.

**Format of an own recording:** one zip from the Android app *Sensor Logger* with `Camera/<epoch>.mp4` (3840x2160, H.264,
about 60 Mbit/s), `Location.csv` (1 Hz), `Gyroscope`, `Accelerometer`, `TotalAcceleration`, `Gravity`, `Orientation` and
others at about 100 Hz, and `Metadata.csv`. `Microphone.mp4` is sound only, not a second camera. New mounts arrive as new
subfolders; treat the subfolder name as the mount name.

**Check of all 36 recordings (MEASURED, 26 December, read remotely):** every zip opens, every video has its index and its
first picture decodes, the GPS never freezes, and the size of the sensor files fits the whole drive. **None of them is corrupt.**
A full checksum needs the complete download, so do that on arrival. What to expect:

| finding | recordings | consequence |
|---|---|---|
| The first pictures look like the same car and the same main lens as in November, but the bonnet edge sits at different heights | all | Reuse focal length and mount position, **measure horizon and yaw for every recording** |
| GPS receiver in a coarse mode (its own speed accuracy 0.6-0.9 m/s instead of 0.05-0.15) | 18 | Speed errors of 0.3-0.8 m/s, against 0.19 m/s. Use this value as a quality input |
| Below 29 pictures per second on average, lowest 22.3 | 5 | Use each picture's own time stamp, never index / 30 |
| GPS gap of 5 s or more, longest 36 s | 7 | Bridge with the accelerometer and widen the uncertainty |
| Night | many | Focal and lane checks need more pictures |
| Snow on the road | several, 8-9 December | No lane markings: take horizon and yaw from the direction of travel |

**YouTube list** (`youtube_videos.csv`, sorted by priority):

| priority | what | videos | usable hours (ESTIMATE) |
|---|---|---|---|
| 1 | Fine position on screen (steps of about 1-3 m). Heading and focal length can be corrected | 678 | 669 |
| 2 | Speed, coarse position or gauge only. Heading drift stays uncorrected | 1,109 | 1,240 |
| 3 | Speed only readable in the instrument cluster, camera or layout varies | 430 | 141 |

Start with three clips, one per main channel, once their rights are cleared: `UnX61pCiAvE` 8:00-13:00 (speed only, truck),
`mSGfKUENlCQ` 1:00-5:00 (position only), `L0xHf6TYnv0` 2:00-7:00 (speed and position). The stamp reader already got the right
values from still pictures of all three. The passages were chosen from stills, so shift them if the car is parked.
While rights are open, use an open dataset with measured motion as a stand-in and as an **independent** reference, for example
comma2k19 (about 33 hours; check licence and download yourself; TanitAD has a reader in `stack/tanitad/data/comma2k19.py`).

## 5. Cleaning up

**Already done (26 December):** the stamp pipeline was copied from the TanitAD repository into this one, so everything about
trajectories is in one place; `Keys.txt` and `.env` are now ignored by git here; caches removed. Nothing on Drive was deleted:
the cloud session may only change files it created itself, and all of those are current.

**For you. The PI approved this list on 26 December 2026.** The approval covers exactly the items in this table, each with the condition in its
"action" column. Anything else needs a new approval. Use the Drive trash (30 days to undo), never permanent deletion, and log every
item with its reason in `docs/DATA_REMOVED.md`.

| item | evidence | action |
|---|---|---|
| `Liebst_ckelweg-2025-08-14_15-15-02` (zip and unpacked folder) | **Proven corrupt:** all 78 GPS rows are identical, the car turned corners meanwhile | Build a small synthetic test for "frozen GPS" first, then remove. `run_demo.py --session 0814` uses it |
| `2026-08-08_14-05-42` | **Proven unusable:** 8.5 s of overlap, 40 m driven, 10 GPS fixes | Remove |
| `St2392_pilot_v3_370-430s.mp4` in `Data` | Superseded: drawn with the path error and focal length of November | Remove, it does not belong in an input folder |
| `1000N-2026-11-03` zip, stored twice with equal size | Probably a duplicate | Compare checksums, keep one |
| `trajlib/`, `pipeline.py`, `render_video.py`, `run_demo.py`, `README.md`, `AUDIT.md`, `__pycache__/` on Drive | Old copies of this repository from August | Remove after checking that nothing is newer than git |
| `work/` on Drive | Scratch files of August. Holds `session_2025-08-11`, see below | Move to `Archive/`, do not delete |

**Do not delete:** `synchronized_output/` and `synchronized_output.zip`. They look like leftovers, and the pairing of pictures and
sensor values in them is wrong by 0.3 s, but they are the **only copy** of the 2025-08-11 recording, whose sensor data is healthy.
Keep one of the two after comparing them.

**Not checked yet:** 16 of the 23 older zips directly in `TrajectoryReconstruction` (ten from the morning of 2026-08-08, four from
2026-08-12, two from 2025-08-14). They are private to the PI, so I could not read them. Run your integrity check first, then
ask the PI about any that fail.

**What counts as proven corrupt.** At least one of: the zip or video cannot be opened after a second download with matching size;
the checksum inside the zip fails; no video index; fewer than 60 pictures; GPS identical in more than half of the moving time;
a required sensor file is missing; under 15 s of common video and sensor time. "Bad quality", "night" and "solver failed" are
**not** corrupt: in August a healthy recording was rejected because our own code had a sign error (76.8 m error, 2.4 m after the fix).

## 6. Target structure

The repository has grown as entry scripts plus numbered studies. Move to one installable package. Keep git history (`git mv`),
move first and change behaviour later, and keep all tests green after every step.

```
TrajectoryReconstruction/
  pyproject.toml, uv.lock          one package "tanittraj", pinned versions, command "tanit"
  src/tanittraj/
    ingest/      drive.py  youtube.py  integrity.py  rights.py
    core/        geometry, time base, frames by time stamp, video reading, filter helpers
    sensors/     today's trajlib: vehicle_frame, accel_source, trajectory, timesync, validate, steering
    video/       tracks, rotation, road_speed, stamp_reader, stamp_delay, focal, fuse   (from the two December studies)
    calib/       profiles, horizon, yaw, focal, height; one result type with source and interval for every value
    quality/     gates, metrics, predicted error, grade
    package/     schemas, writer, reader, exporters (TanitAD episode, CSV)
    render/      overlay, evidence reel, verify_overlay
    describe/    segment facts, Claude captions
    search/      embeddings, query planner, ranking
    db/          models, migrations
    jobs/        queue, stages, daily run, report
    api/         HTTP interface for the dashboard
    cli.py
  web/           dashboard
  configs/       vehicles.yaml  mounts.yaml  camera_profiles.yaml  stamps/<layout>.yaml  pipeline.yaml
  tests/         unit, golden, end_to_end, fixtures (synthetic or cleared material only)
  deploy/        compose.yaml, daily job definitions for Linux and Windows, backup scripts
  docs/          HANDOVER, CHANGES, AUDIT, retractions, MACHINE, RUNBOOK, decisions/
  studies/       as is: evidence for past decisions, never imported by the package
  legacy/        the two original notebook folders, run_demo.py
```

```
Google Drive: TrajectoryReconstruction/          Local data disk: $TANIT_DATA/
  Data/            own recordings (input)          inbox/      downloads, checked, then hard-linked
  Data_YouTube/    approved videos (input)         work/       scratch per run, deleted after success
  Measurements/    published packages (output)     packages/   <measurement id>/<run id>/
  Archive/         old material, see section 5     db/ backups/ logs/
```

Things to merge or drop while moving:

* `pipeline.py` (1,219 lines, 53 options) becomes stages. Per-vehicle and per-mount values move from options into `configs/`.
* The stamp scripts were written as research code with one-line functions and names like `t1`. Rewrite them readably, one module at a
  time, against the golden numbers in Appendix A.
* Calibration steps still assume 1080p pixel rows. Make them resolution-independent, or keep the 1080p conversion as a fixed stage.
* `stack/tanitad/data/trajrecon` in TanitAD is a second copy of the library. Replace it by a dependency on this package.

## 7. Pipeline A: own recordings

Proven steps. Keep the method, improve the code.

| # | stage | method | proven by, and the gate |
|---|---|---|---|
| 1 | `integrity` | Size, zip checksums, video index, picture count, sensor files, GPS checks from `quality.py` | Rules in section 5. Fail: `corrupt` |
| 2 | `normalise` | Convert 4K to 1080p, **keeping every picture's time stamp** (command below) | 45,846 of 45,846 time stamps identical |
| 3 | `sync` | Picture rotation against gyro. Three frequency bands must agree | Oberer Brand: bands within 4 ms, score 0.99. No agreement: reject. The file's `creation_time` is the END of the recording |
| 4 | `vehicle_frame` | One rotation phone to car per recording. Measure the sign of "up" and "forward" against GPS, do not assume it | Android and iPhone differ in sign |
| 5 | `accel` | Raw `TotalAcceleration`, gravity direction held fixed. Never the phone's own gravity or orientation estimate | Correlation 0.94 against 0.27; error after 30 s without GPS 3.6 m against 9.9 m |
| 6 | `solve` | Kalman filter plus smoother over the whole recording. **The state is the rear axle**; the phone offset belongs in the GPS measurement model | See the turn error in section 14 |
| 7 | `validate` | Hide every 5th GPS fix, refit, compare; plus 10 s and 30 s gaps | Table in section 3 |
| 8 | `calibrate` | Start from the camera profile. Measure horizon and yaw per recording. Check the focal length against the picture | Values below |
| 9 | `render`, `verify` | Draw the path, then measure whether it stays in the lane (`tools/verify_overlay.py`) | Oberer Brand: angle 0.00 deg, offset 0.01 lane widths at 10 m |
| 10 | `describe`, `package`, `index` | Sections 9 to 11 | Schema check |

```bash
ffmpeg -i Camera/<id>.mp4 -map 0:v:0 -map_metadata 0 -copyts -fps_mode passthrough -enc_time_base:v demux \
  -vf scale=1920:1080:flags=area -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
  -video_track_timescale 90000 -movflags +faststart out.mp4      # needs ffmpeg 6.1 or newer
```

**Camera profiles (MEASURED, 1080p pixels, Galaxy S24 Ultra in an Audi A6 e-tron):**

| profile | focal length | height | ahead of rear axle | per recording |
|---|---|---|---|---|
| main lens | 1290 px | 1.25 m (tape) | 1.996 m (tape) | horizon rows 434-467, yaw -0.61 to -0.79 deg |
| ultra-wide lens (0.6x) | 785 px | 1.163 m (from the road) | 1.996 m assumed | horizon 544.5, yaw -8.85 deg |

Decide which lens was used by measuring the focal length from the picture first (about 1240 against 800 px), then load the profile.

**Improvements worth making, in this order:** (1) run the 32 waiting recordings and learn from the failures; (2) car reversing at the
start is rejected today because the speed model only goes forward; estimate direction from the picture instead of cutting the start;
(3) leaning and pitching of the body moves the drawn path by about 10 % at 16 m; correct it from the filter's acceleration;
(4) in coarse GPS mode, add the speed from the road surface (section 8, step 5) as an extra measurement. This is the most promising
gain for the 18 affected recordings (HYPOTHESIS, test it with the hidden-GPS check).

## 8. Pipeline B: videos with a stamp or gauge

A **measurement** is one uncut, real-time, moving piece of a video, at most 10 minutes long. Longer drives are split.

| # | stage | method | proven by, and the gate |
|---|---|---|---|
| 1 | `rights`, `fetch` | Section 2. Highest resolution, store the checksum | No approved row: stop |
| 2 | `scan` | Find cuts, title cards, parked and dark parts, stamp layout, and the playback speed: clock on screen against video time | Rate must be 0.995-1.005 (PROPOSAL). Many channels speed up parts |
| 3 | `read` | Text recognition on the stamp boxes only. Read at 1 Hz plus around changes; take the majority per second; drop jumps | 99.8-100 % of test crops with a clean imitated stamp. Expect less on real ones |
| 4 | `rotation` | Follow points between pictures 0.1 s apart, fit the camera rotation with the **direction of travel held fixed**. A free fit mixes up turning and sideways motion | Free fit failed for several seconds in a tight bend; the fixed one did not |
| 5 | `road_speed` | Bird's-eye strips of the road, brightness changes **along** the road only, static pattern removed, best speed tracked over time | Typical error 0.3-0.8 m/s without reading the stamp |
| 6 | `delay` | Slide the stamped speed over the road curves; combine with the usual 0.6 +- 0.3 s | Finds 0.3-0.5 s where 0.6-0.7 s was true, so it is biased low. Improve this |
| 7 | `focal` | Picture alone gives a wide interval. With stamped positions, the turn angle fixes it | Started 20 % wrong, ended within 2-3 % (one section) |
| 8 | `fuse` | Joint least-squares fit: speed on 0.4 s knots, stamped speed, position steps, slow heading corrections (0.015 rad/s) if positions exist | Table in section 3 |
| 9 | `quality`, `render`, `describe`, `package`, `index` | As pipeline A | Sections 9 to 11 |

* **Stamp layouts are configuration.** One `configs/stamps/<layout>.yaml` per layout: boxes, number formats, unit, update rate, picture mask,
  road patch. Detect the layout from the first minute; an unknown layout goes to `needs_review`.
* **Round gauges** (Prague videos) need the needle reader in `studies/2026-12-23-prague-youtube`. All positions in it are fixed numbers
  for that one car. The lateral-acceleration dot hides behind the digits during hard braking; those pictures must be left out.
* **Unknown cars.** Height comes out of step 5 once speed is known. The distance camera to rear axle does not: use 1.7 m for a car dashcam
  and 3 m for a truck (both ESTIMATE), label it as assumed, and include its effect in the uncertainty.
* **Speed-only videos** (all of BigRigTravels) have no protection against heading drift. We saw 26 deg in 20 s on a bridge at dusk.
  They may not get grade A.
* **Computing time (MEASURED on 4 processor cores):** 4.5 minutes for a 2.9-minute clip, half of it reading text at 5 Hz.
  At that speed the 2,050 usable hours take about **4.5 months** non-stop. Reading at 1 Hz should bring it close to real time (ESTIMATE).
  Process priority 1 first, and give the daily job a time budget.
* **Disk (ESTIMATE at 3 Mbit/s):** 1.35 GB per hour, so about 2.8 TB for the usable hours and 6 TB for everything on the list.
  Download in portions, and ask the PI before going past the available space.

## 9. The measurement package

One folder per run, written to a temporary name and renamed when complete. A published package is never changed; a new run makes a
new folder and the old one is marked `superseded`.

```
own_20261121T150049/r_3f9c1a/            yt_L0xHf6TYnv0_000120/r_81be07/
  manifest.json       ids, source, checksums of all files, code version, config checksum, times
  trajectory.parquet  one row per video picture
  calibration.json    camera and mount
  quality.json        metrics, gates, predicted error, grade
  evidence.mp4        the video with the path drawn into it
  description.md      short text for people; description.json for the search
  thumbnail.jpg, log.txt
```

**Trajectory columns.** `frame`, `t_s` (video time), `t_utc` (if known), `x_m`, `y_m` (rear axle; x east and y north for own recordings,
start direction = x where no compass exists), `yaw_rad` (counter-clockwise), `v_ms`, `yaw_rate_rads`, `a_long_ms2`, `a_lat_ms2`,
`sigma_xy_m`, `sigma_yaw_rad`, `sigma_v_ms`, `valid`, `lat`, `lon` (if known). Everything in metres, seconds and radians. Store **one** path and
cut the usual "3 s past, 5 s future" windows when reading; the old per-picture windows were 150 times larger and disagreed with each other.
Steering angle is undefined below 1.5 m/s: deliver a mask, never a made-up zero.

**Calibration file.** Every value has the same shape:

```json
{"schema": "tanit.calibration/1", "image": {"width": 1920, "height": 1080}, "profile": "s24u_main__a6etron",
 "focal_px":     {"value": 1290.0, "low": 1278, "high": 1297, "method": "road points in turns", "status": "measured"},
 "horizon_row":  {"value": 438.0,  "low": 437,  "high": 441,  "method": "direction of travel, 2199 pairs", "status": "measured"},
 "yaw_deg":      {"value": -0.61,  "low": null, "high": null, "method": "lane check, 1483 pictures", "status": "measured"},
 "height_m":     {"value": 1.25,   "low": null, "high": null, "method": "tape", "status": "operator"},
 "ahead_of_rear_axle_m": {"value": 1.996, "low": null, "high": null, "method": "tape", "status": "operator"}}
```

`status` is one of `measured`, `operator`, `profile`, `assumed`. Store each value **once**: an earlier file kept the lateral offset twice with
two different values and misled a whole review. Intervals say which method made them.

**Evidence video.** 1280x720 picture with the path of the next 5 s, bird's-eye view beside it, and a footer with time, speed, stamp reading,
grade and run id. Real time, time stamps respected. Own recordings: the whole drive. YouTube: a reel of 60 to 90 s with the tightest turn,
the passage with the worst quality value, and a random one. The worst passage is mandatory; a reel of good moments proves nothing.

**Description.** At most 80 words: where and when, road type, light and weather, notable manoeuvres, length, and what limits the quality.
Numbers come from the data, only the wording from Claude.

## 10. Quality

Two questions, kept apart: *how large is the error likely to be?* and *does anything look wrong?*

**Predicted error** is the main number, in metres after 5 s, with an interval, for own and YouTube measurements alike. It is the only fair way to
show both in one chart. How to get it:

1. Run **every own recording through pipeline B as well**, with an imitated stamp in each of the real layouts. Now both a video-only path and
   a better reference exist for hours of driving in day, night, rain and snow.
2. Fit the error from the quality metrics (turn rate, share of matched road, reading rate, delay interval, speed mode, light). Check it on
   recordings the fit has not seen; split by recording, never by window.
3. Use an independent reference as well, because own GPS appears on both sides: an open dataset with survey-grade positions, or a second phone
   in the same car.

| gate | own recordings | videos | on failure |
|---|---|---|---|
| input | integrity rules, section 5 | clock rate, no cuts, moving | `corrupt` / skip the piece |
| time | sync bands agree, score >= 0.25 | delay interval narrower than 0.8 s | reject / review |
| speed | hidden-GPS speed error | stamp against road surface | grade |
| heading | hidden-GPS heading error | leftover against stamped positions (1.4-2.4 m seen), size of the slow correction | grade |
| camera | focal within 5 % of the profile, lane check | focal interval, plausible height (1.0-1.7 m car, 2-3 m truck) | review |
| picture | path stays in the lane, prediction meets outcome | same, where lanes are visible | review |

**Grades (PROPOSAL, based on 5 recordings only):** A = predicted error after 5 s up to 1 m and no failed gate; B = up to 2 m; C = up to 4 m, usable
for search but not for training; R = rejected. Speed-only videos: B at best until the drift is under control. The existing limits in
`diagnose.py` (reject above 12 m) are far too generous for training data.

**A person looks at samples:** the first three measurements of every new channel, layout or mount, everything in `needs_review`, and 2 % at random.
The verdict is stored and compared with the grade. That tells you whether the grades mean anything.

## 11. TanitDB

**Files hold the data, the database holds everything you search, sort and count.** Trajectories stay in Parquet, videos stay files; the
database can be rebuilt from the packages at any time (`tanit db rebuild`, tested monthly).

Recommended parts (PROPOSAL, few and boring on purpose): PostgreSQL 17 with `pgvector` in one container, Python 3.12, SQLAlchemy and Alembic,
FastAPI, a job queue inside PostgreSQL (`SELECT ... FOR UPDATE SKIP LOCKED`), no separate message broker. DuckDB for ad-hoc analysis over the
Parquet files.

```sql
CREATE EXTENSION vector; CREATE EXTENSION pg_trgm; CREATE EXTENSION cube; CREATE EXTENSION earthdistance;

CREATE TABLE channel (
  id bigserial PRIMARY KEY, name text UNIQUE NOT NULL, url text, priority smallint NOT NULL,
  rights_status text NOT NULL DEFAULT 'unknown' CHECK (rights_status IN ('unknown','permission','licence','own','denied')),
  rights_evidence text, approved_by text, approved_on date,
  CHECK (rights_status IN ('unknown','denied') OR (rights_evidence IS NOT NULL AND approved_by IS NOT NULL)));

CREATE TABLE source_file (
  id uuid PRIMARY KEY, kind text NOT NULL CHECK (kind IN ('own','youtube','dataset')), channel_id bigint REFERENCES channel,
  external_id text NOT NULL, name text NOT NULL, mount text, bytes bigint, sha256 char(64), path text,
  state text NOT NULL, integrity jsonb, first_seen timestamptz NOT NULL DEFAULT now(), fetched_at timestamptz,
  UNIQUE (kind, external_id));
CREATE UNIQUE INDEX ON source_file (sha256) WHERE sha256 IS NOT NULL;          -- the same file twice is found, not processed twice

CREATE TABLE measurement (
  id text PRIMARY KEY, source_id uuid NOT NULL REFERENCES source_file, t0_s double precision, t1_s double precision,
  recorded_at timestamptz, title text, state text NOT NULL, grade char(1), err5_m real, current_run uuid);

CREATE TABLE run (
  id uuid PRIMARY KEY, measurement_id text NOT NULL REFERENCES measurement, pipeline text NOT NULL, code_version text NOT NULL,
  config_sha char(64) NOT NULL, input_sha char(64) NOT NULL, state text NOT NULL, error_code text, error_text text,
  started timestamptz, finished timestamptz, cpu_s real, UNIQUE (measurement_id, code_version, config_sha, input_sha));
CREATE TABLE stage_run (
  run_id uuid REFERENCES run, stage text, attempt smallint, state text, started timestamptz, finished timestamptz,
  metrics jsonb, log_path text, PRIMARY KEY (run_id, stage, attempt));

CREATE TABLE calibration (run_id uuid PRIMARY KEY REFERENCES run, profile text, focal_px real, horizon_row real, yaw_deg real, height_m real, doc jsonb NOT NULL);
CREATE TABLE quality     (run_id uuid PRIMARY KEY REFERENCES run, err5_m real, err5_low real, err5_high real, grade char(1), gates jsonb NOT NULL, metrics jsonb NOT NULL);
CREATE TABLE artifact    (run_id uuid REFERENCES run, kind text, path text, bytes bigint, sha256 char(64), PRIMARY KEY (run_id, kind));

CREATE TABLE segment (                                                         -- 30 s pieces, the unit of search
  id bigserial PRIMARY KEY, run_id uuid NOT NULL REFERENCES run, t0_s real, t1_s real, lat double precision, lon double precision, line jsonb,
  length_m real, v_mean real, v_max real, turn_deg real, stops smallint, manoeuvres text[], light text, weather text, road_type text, surface text,
  facts jsonb, caption_en text, caption_de text, err5_m real, text_vec vector(1024), image_vec vector(1152),
  fts tsvector GENERATED ALWAYS AS (to_tsvector('simple', coalesce(caption_en,'') || ' ' || coalesce(caption_de,''))) STORED);
CREATE INDEX ON segment USING hnsw (text_vec vector_cosine_ops);
CREATE INDEX ON segment USING hnsw (image_vec vector_cosine_ops);
CREATE INDEX ON segment USING gin (fts);

CREATE TABLE job (id bigserial PRIMARY KEY, measurement_id text, stage text, priority smallint, run_after timestamptz DEFAULT now(),
  attempts smallint DEFAULT 0, locked_by text, locked_until timestamptz, state text NOT NULL DEFAULT 'waiting', last_error text);
CREATE TABLE review (id bigserial PRIMARY KEY, run_id uuid REFERENCES run, reviewer text, verdict text, reasons text[], note text, at timestamptz DEFAULT now());
CREATE TABLE ai_usage (at timestamptz DEFAULT now(), purpose text, model text, input_tokens int, output_tokens int, usd numeric(10,5), run_id uuid);
CREATE TABLE daily_report (day date PRIMARY KEY, doc jsonb NOT NULL);
```

```
found -> [waiting for rights] -> fetching -> verified -> queued -> processing -> published -> superseded
                                     |                                 |-> needs_review -> published or rejected
                                     '-> corrupt                       '-> failed (3 attempts, then a person)
```

`run` is unique per input, code version and configuration: running the daily job twice does nothing the second time, and a new code version makes
new runs without losing the old ones. Identify files by SHA-256. The current registry uses size and date, which a re-upload changes.

### Semantic search

A question such as *"roundabout at night in the rain, slower than 30 km/h, good quality"* has two kinds of content. Hard facts go to
SQL, the rest to similarity.

1. **Facts per segment** come from the trajectory, never from a language model: speed, turn angle, stops, manoeuvre tags by rule (turn, roundabout, stop,
   lane change, motorway speed), light from sun position and picture brightness, distance and place for own recordings.
2. **Captions.** Four stills per segment (768x432) plus the facts go to Claude, which returns a fixed schema: road type, surface, weather, light,
   traffic, notable objects, one sentence in English and one in German. Do not send coordinates or street names.
3. **Embeddings** run locally. The Claude API reference I used lists no embedding service. Candidates: `BAAI/bge-m3` for text (German and English) and a
   SigLIP 2 model for pictures. Check licence and current alternatives, and store the model name with every vector.
4. **Query.** Claude turns the question into a small, validated filter object plus a rest text. **Your code** builds the SQL from the validated object;
   the model never writes SQL. Merge three rankings (filters with text vectors, picture vectors, word search) by reciprocal rank.
5. **The page shows how the question was understood**, as editable chips ("night", "rain", "< 30 km/h", "grade A-B"). Without Claude, plain filters
   and word search still work.

Using the Claude API: official Python SDK, structured output through `client.messages.parse()`, low effort for captions. Check `stop_reason`
before using a reply (refusals and schema failures come back as normal responses). Send captions through the Batches API: half the price, results in any
order, match them by `custom_id`. Log every call into `ai_usage`, and stop at the monthly limit from the configuration.

Model names, prices and a cost estimate are in the private copy on Drive. Compare the strongest and the cheapest current model on 100 segments and let the PI choose.

Measure the first 100 calls and replace the estimate. **Search needs a test set:** 60 real questions, half of them German, with the right segments marked by a
person. Target: 8 of 10 right answers within the first ten hits (PROPOSAL), checked on every change of prompt or model.

## 12. The dashboard

A web page on the local machine, reachable from the home network only, with a login. Suggested: Vite, React and TypeScript, Tailwind with shadcn/ui, TanStack
Query and Table, MapLibre for maps, uPlot for charts with many points. Types are generated from the FastAPI schema.

| page | must answer |
|---|---|
| **Overview** | Did last night work? How much is done, waiting, blocked, failed? Hours published per week, own and YouTube. What needs me today? |
| **Measurements** | Search bar on top, results as cards or table, map beside it, filters for source, grade, date, light, road, state |
| **Measurement** | Evidence video, map and curves (speed, yaw rate, expected error) on **one shared time axis**: hover or scrub anywhere and all follow. Calibration with source per value. Quality gates in plain words. Runs compared side by side. Download package |
| **Quality** | Predicted error, own against YouTube, per channel, layout, light and speed. Share of each grade. Do grades agree with reviewers? Change between code versions |
| **Processing** | Queue, running stage with progress and expected end, failures grouped by cause, retry button, log, disk and time budget |
| **Review** | One measurement at a time: worst passage first, keys for good, bad and unsure, reason required for bad |
| **Sources** | Channels with rights status and evidence, recordings by mount, input folder health |
| **Costs** | Claude spending per purpose and month against the limit |

**Look and feel.** Calm and precise, like a good measuring instrument, not a decorated admin template. Dark and light theme with equal care. One neutral scale, one
accent colour, and colours with fixed meaning: own recordings and YouTube always keep their colour; grades use colour **and** letter. Generous spacing, 8 px grid, one typeface
with tabular figures for numbers. No decoration that carries no information. Every chart has a unit, a sample size and a sentence saying what it shows. Real empty,
loading and error states ("No measurement matches. Remove 'rain'?"). Works on a phone for the overview.

**Accept it only if:** the overview loads in under 1 s and search answers in under 2 s with 100,000 segments of test data; video, map and curves stay within one
picture of each other; full keyboard use and WCAG 2.2 AA contrast; Playwright tests cover search, scrubbing, review and retry; and someone who has never seen it can say within ten seconds whether last night went well.

## 13. The daily job

`tanit daily`, every night at 02:30 local time:

1. Take the lock. If the last run still works, extend nothing and leave.
2. `tanit doctor`: disk, database, Drive access, ffmpeg version, key present (yes or no, never the value).
3. List both input folders. New, changed or finished uploads become rows. A file counts as complete when its size has not changed for 30 minutes.
4. Copy, checksum, integrity check. Corrupt files are reported, not deleted.
5. Queue what is unprocessed, or was processed by an older major version, up to the time budget: own recordings first, then priority 1.
6. Work through the stages. Each is restartable; a failed one is retried twice with growing pauses, then waits for a person.
7. Collect finished caption batches, update embeddings, refresh the quality fit once a week.
8. Back up the database, delete scratch older than 7 days, keep 20 % of the disk free.
9. Write `daily_report` and send a short message: new, published, failed with reason, needs review, disk, cost. **No message by 08:00 means it broke**, so let a second, independent
   timer check for the report.

```ini
# Linux: /etc/systemd/system/tanit-daily.timer, with a matching tanit-daily.service that runs "tanit daily"
[Timer]
OnCalendar=*-*-* 02:30:00
Persistent=true
[Install]
WantedBy=timers.target
```

```powershell
# Windows, as the user who can see the Drive folder
$a = New-ScheduledTaskAction -Execute "tanit.exe" -Argument "daily"
$t = New-ScheduledTaskTrigger -Daily -At 02:30
$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName TanitDaily -Action $a -Trigger $t -Settings $s
```

Both variants catch up after the machine was off. On Windows, a Drive folder mounted by the Google app does not exist before login; the Drive API does not have that problem.

## 14. Mistakes already made. Do not repeat them

| mistake | how it showed, and what it cost | rule |
|---|---|---|
| Phone position subtracted twice | Path 0.8-1.7 m wrong after 5 s in turns, perfect on straight roads. Survived four months of checks | **Straight roads cannot prove a path.** Always report turns separately |
| Focal length fitted with that wrong path (1430 instead of 1290 px, 700 instead of 785) | It even "confirmed" the height measured by tape | A value measured through another value is only as good as that one. Confirm with a method that does not share it |
| Video time taken from `creation_time`, or from the first GPS fix | Labels on the wrong picture, 0.3 s = 3.3 m | Only the gyro match sets the offset. No match: reject |
| Picture fetched by index in a video with varying picture rate | Overlay 12 pictures off, visible jumps at night | Always use the picture's own time stamp |
| Re-encoding moved time stamps to a fixed grid | Up to 16.7 ms, 0.4 m at 25 m/s | Compare all time stamps after every conversion |
| Older ffmpeg ignored an option and returned nothing | 0 of 60 pictures, no error | Check versions at start; zero output is an error |
| Frozen GPS not noticed | Smooth, confident, completely wrong path | Integrity checks come first |
| "Quality unknown" treated as "good" (an empty value passed the test) | Forward direction reversed, 76.8 m error, healthy recording rejected | Unknown is never a pass. Test every gate with missing values |
| Accuracy field 0 read as "perfect" | Constant heading | 0 means unknown on this phone |
| Gravity direction assumed as on Android | iPhone turns came out mirrored | Measure signs per recording |
| Phone's own orientation used to remove gravity | It hid the car's acceleration; sensor was blamed for months | Use the raw sensor with fixed gravity |
| Filter started at the first GPS fix although the start was skipped | 249 m off | Start from the first fix that is used |
| Air pressure used for road slope | Speed channel got worse, one gap 153 m off | Off, unless proven on new data |
| A check looked at 5-14 m while the complaint was about the far range | A better calibration was thrown away | Before a check may decide, print what it looks at |
| Lane detector followed the grass edge | Weeks of wrong lane numbers | Draw a detector's input into the picture before believing its statistics |
| Video stabilisation left on | Camera direction drifted by 3 deg | Stabilisation off, rigid mount |
| Rotation and direction of travel fitted freely together | Turn seen as sideways motion for seconds | Hold the direction of travel fixed |
| Dust and compression copied from the previous picture look like "speed zero" | Speed tracker stuck at 0 | Remove the static pattern; allow 0 only if nothing moves |
| Heading correction added twice in the fit | Positions 17 m off instead of 2 m | After each change, check that the leftover error shrinks |
| Stamp delay ignored | 0.5 s doubles the error after 5 s | Estimate it per layout |
| Letter O read as "O mph" | Standing still became "no value" | Layout-specific corrections with tests |
| Cause named without looking ("a truck filled the view") | It was a bridge with nothing to track | Look at the pictures before writing the reason |
| OpenCV 5 changed an output shape | Lane step crashed | Pinned versions, one deliberate upgrade at a time |

## 15. Work plan

Every phase ends with something the PI can open. If a check fails, stay in the phase.

| phase | content | done when |
|---|---|---|
| **0 Reproduce** | Section 1 | Appendix A numbers within 5 % on your machine |
| **1 Order** | Package layout, integrity stage, inventory of all recordings including the 16 unchecked, approved cleaning list carried out | Tests green, `tanit check` gives a verdict for every file, `DATA_REMOVED.md` complete |
| **2 Own recordings** | Pipeline A as stages, profiles, package writer. Run all 36 | 36 packages, or a stated reason for each that failed; the PI has watched 5 evidence videos including the worst |
| **3 Database and daily job** | TanitDB, queue, daily run, report, backup | Seven nights in a row without help; a restore from backup was tried; a kill in the middle of a run leaves nothing half-published |
| **4 Dashboard** | Overview, measurements, measurement, processing, review | Acceptance list in section 12 |
| **5 Video pipeline** | Rewrite of the stamp scripts, layouts as configuration, rehearsal of all own recordings, predicted error | Golden numbers within 10 %; predicted error holds on recordings the fit has not seen; tested against one independent reference |
| **6 First videos** | The three test clips, then one approved channel | Results for the three clips shown honestly, including failures; then 20 hours of one channel |
| **7 Search** | Captions, embeddings, query understanding, test set | Target in section 11 |
| **8 Scale** | Speed, disk plan, more channels | Processing keeps up with downloads for two weeks |

Phases 4 and 5 can run side by side. Do not start mass downloads before phase 5 is finished: without a predicted error you cannot tell good videos from bad ones.

### Ready for production means

* **Correct:** unit tests, golden tests on real recordings (kept outside git), a synthetic drive with a known path through both pipelines, tests for every row of section 14.
* **Repeatable:** same input, code and configuration give the same file checksums; all versions pinned; one command sets up a new machine.
* **Safe to interrupt:** atomic writes, restartable stages, locks that expire.
* **Visible:** structured logs with run id, metrics per stage, a page that shows failures by cause, an alarm for silence.
* **Protected:** key scan before every commit and in CI; dashboard not reachable from outside; backups encrypted; faces and number plates blurred before anything leaves the machine for other people.
* **Documented:** `RUNBOOK.md` with "what to do if" for the ten most likely failures; one page per important decision in `docs/decisions/`.
* **Released:** changes through pull requests with green CI; a new major version first runs on ten fixed recordings and is compared with the old one before it may replace results.

## 16. Decisions for the PI

| question | my recommendation |
|---|---|
| Which YouTube channels may be downloaded, and on what basis? | Write to the owners of Roadcamz and Dashcam Diner first: most usable position stamps. Ask for original files |
| Removal list in section 5 | **Approved on 26 December 2026.** Nothing open |
| Should `TrajectoryReconstruction` stay public? | Make it private before packages, layouts or lists get close to it |
| May stills with faces and number plates go to the Claude API? | Blur them first |
| Model for mass captions and monthly limit? | Compare on 100 segments, then decide |
| How much disk and computing time? | 4 TB and one machine that may run at night are enough for own recordings and priority 1 |
| Recording routine | 10 s standing still at the start, stabilisation off, same mount, tape height again after each re-mount, one checkerboard video per lens |

## Appendix A: reference numbers

Own recordings, hidden-GPS check: table in section 3. Export of Oberer Brand: 44,870 of 45,846 pictures with a full window.
Rehearsal, clips cut from Oberer Brand (pictures 15234-18834, 22437-26037, 35042-40442, 40445-45605), focal 640 px at 960 px width:

| clip | speed and position: average / after 5 s | speed only | position only |
|---|---|---|---|
| a | 0.47 / 0.90 m | 0.52 / 1.06 | 0.52 / 0.93 |
| b | 0.51 / 0.91 m | 0.60 / 1.08 | 0.62 / 1.04 |
| c | 0.48 / 1.01 m | 0.54 / 1.25 | 0.51 / 0.99 |
| d (never used for tuning) | 0.30 / 0.55 m | 0.31 / 0.58 | 0.41 / 0.67 |

In the turns of clip b the error is 1.17 m on average and 1.97 m after 5 s (speed and position).

## Appendix B: where to find what

| topic | place |
|---|---|
| Sensor pipeline, options, reasons | `pipeline.py`, `trajlib/`, `CHANGES.md`, `AUDIT.md` |
| Calibration claims that turned out wrong | `docs/CALIBRATION_RETRACTIONS.md` |
| Focal length studies | `studies/2026-12-22-focal-2026-11-21`, `studies/2026-12-22-focal-1000N` |
| Path from video alone | `studies/2026-12-22-video-only-trajectory` |
| Round gauges | `studies/2026-12-23-prague-youtube` |
| Stamps, road speed, delay, fusion | `studies/2026-12-23-dashcam-stamp-trajectory` |
| Remote check of the recordings | `studies/2026-12-26-recording-check` |
| Example of a small complete package | `handover/2026-11-03_1000N_pilot_150-210s` |
| Export to TanitAD episodes | TanitAD: `stack/tanitad/data/trajrecon/contract.py` |
