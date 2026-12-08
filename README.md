# schumann-core

Open-source extraction engine that converts real-time Schumann Resonance spectrogram images into calibrated, UTC-normalized numerical datasets.

## Architecture & Responsibilities
1. **Station profile (`profiles/*.toml`):**
   - Declarative layout of one upstream image: source URL, exact image size, plot and colorbar boxes, time axis (`days`, `day_width_px`, `minutes_per_px`), station time zone, overlay areas to ignore (logo), white frame lines and the pixel-font glyphs of the date labels.
   - All coordinates are measured on real images. A different layout fails validation and must be re-measured by a person; images are never rescaled.
   - Default: `profiles/tomsk-sos70.toml` (Tomsk Space Observing System, `https://sos70.ru/provider.php?file=shm.jpg`). Select another with `--profile` or `STATION_PROFILE`.

2. **Acquisition (`fetcher.py`):**
   - HTTP timeouts, retry backoff, a 5 MB download cap, an image pixel cap, and checksum comparison to skip redundant processing.
   - No automatic fallback to another station: different stations use different color scales and cannot form one series. Without the source, the run fails (non-zero exit).

3. **Dynamic Colorbar Calibration (`calibrator.py`):**
   - Crops the vertical color legend bar from the image and maps its gradient from bottom (`0`) to top (`1000`); each plot pixel gets its nearest color index (Euclidean distance in CIELAB/RGB).
   - The `0..1000` scale is a **relative position on the color legend**, not a physical amplitude.

4. **Layout validation & image-anchored time axis (`extractor.py`):**
   - Validates the exact image size, the white frame lines and the palette ends (black at the bottom, white at the top). Any mismatch raises `LayoutError`.
   - Each pixel column has a fixed time: day start (station time zone) + column × `minutes_per_px`. The first canvas day is "today − (days − 1)", or one day earlier when the canvas has not rolled over yet, and must match the date labels read from the image (`StaleSourceError` otherwise).
   - The data end is the rightmost non-black column outside the ignored overlays; data older than `max_staleness_minutes` is published with `quality.status = "offline"` and is not ingested.
   - Columns without data (station downtime, black gaps) are **omitted** from `timestamps_utc` (never written as zeros) and counted in `quality.missing_columns`. `timestamps_utc` may therefore have gaps.
   - Detects full-white saturation (`whiteouts`) for `quality.saturation_ratio`.

5. **Output & Containerization:**
   - Writes `latest_24h.json` and `latest_72h.json` atomically (write to `.tmp` then `os.replace`) to `/data/output/`. Validation errors leave the previous files untouched.
   - Optionally POSTs incremental slices to an ingestion webhook (`INGEST_WEBHOOK_URL`, `INGEST_WEBHOOK_TOKEN`). A webhook failure makes the run exit non-zero.
   - Built as a minimal Python 3.12+ Docker image (`Pillow`, `numpy`, `httpx`) designed to run as an ephemeral scheduled job every 10–15 minutes.

## Output format
`latest_24h.json` (last 24 h) and `latest_72h.json` (whole canvas) share one JSON layout, and the webhook receives the same layout in chunks of up to 288 timestamps:

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | Layout version (`2.0.0`) |
| `source` | `"tomsk"` or `"cumiana"` | Station of the image |
| `station_timezone_original` | string | Station time zone, e.g. `UTC+7` |
| `generated_at_utc` | string | UTC ISO-8601 ending in `Z` |
| `frequency_axis_hz` | list of floats | One value per intensity column |
| `timestamps_utc` | list of strings | UTC ISO-8601 ending in `Z`, ascending; may have gaps |
| `intensities` | list of lists of int or `null` | One row per timestamp, one int `0..1000` per frequency (relative color position, not physical amplitude), or `null` for a cell under an ignored overlay (e.g. the station logo): no data, never a measurement |
| `harmonics` | object | Keys `"7.83"`, `"14.3"`, `"20.8"`, `"27.3"`, `"33.8"`; one list per key with one value per timestamp: int `0..1000`, or `null` when every cell of the band is under an overlay |
| `quality` | object | `status` (`ok`, `degraded`, `offline`), `missing_columns` (int >= 0), `saturation_ratio` (0..1) |

`validate_dataset_contract` in `extractor.py` enforces this layout before anything is written or sent. Receivers should upsert by `source` and timestamp: once a day the whole 72 h canvas is sent again so late-filled columns replace earlier values. A later `null` must never overwrite a stored value, except when the frequency axis length changed: then the new payload wins entirely, nulls included.

## Configuration
| Variable | Default | Purpose |
|---|---|---|
| `STATION_PROFILE` | `profiles/tomsk-sos70.toml` | Station profile file |
| `OUTPUT_DIR` | `/data/output` | Output directory |
| `USER_AGENT` | `schumann-core/<version>` | HTTP User-Agent sent upstream |
| `HTTP_TIMEOUT_SECONDS` / `HTTP_MAX_RETRIES` | `15` / `3` | Download timeout and attempts |
| `COLOR_SPACE` | `cielab` | Palette matching space |
| `INGEST_WEBHOOK_URL` / `INGEST_WEBHOOK_TOKEN` | empty | Optional ingestion webhook |

## Tests
```
python -m unittest discover -s tests
```
The suite runs on synthetic images that reproduce the profile layout. Regression tests on real upstream images are skipped unless `SCHUMANN_GOLDEN_DIR` points to a directory with the images listed in `tests/test_golden_tomsk.py` (they are not redistributed here).
