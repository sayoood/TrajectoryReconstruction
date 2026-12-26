# Remote check of the recording zips (2026-12-26)

Checks a Sensor Logger zip on Google Drive (shared by link) without downloading it, by reading only the needed byte ranges.

| script | what it does |
|---|---|
| `insp.py` | opens the zip directory, lists members, reads `Location.csv` and `Metadata.csv` |
| `video_index.py` | the camera MP4 is compressed inside the zip and its index sits at the end: resumes the stream near the end and reads picture count, length and size |
| `first_picture.py` | decodes the first picture from the start of the file plus that index |
| `test_schema.py` | runs the TanitDB schema of `docs/HANDOVER.md` on a small PostgreSQL and tests its constraints |

`ids.tsv` (kind, Drive id, name, size) is needed and not kept here, because this repository is public.

**Result (MEASURED):** 36 of 36 recordings open, have a complete video index, decode their first picture and have a GPS track that never
freezes; 7.2 hours, 763,213 pictures, 184.5 GB. Not covered: checksums over the full files. For local files none of this
is needed: `unzip -t` and `ffprobe` do the same.
