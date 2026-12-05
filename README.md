# schumann-core

Open-source extraction engine that converts real-time Schumann Resonance spectrogram images into calibrated, UTC-normalized numerical datasets.

## Architecture & Responsibilities
1. **Acquisition (`fetcher.py`):**
   - Primary source: Tomsk Space Observing System (`sos70.ru` / `sosrff.tsu.ru` spectrogram PNG).
   - Fallback source: Cumiana VLF Station (`vlf.it`).
   - Implements HTTP timeouts, retry backoff, and checksum comparison to skip redundant processing when the upstream image has not changed.

2. **Dynamic Colorbar Calibration (`calibrator.py`):**
   - Instead of relying on hardcoded RGB tables, the extractor crops the vertical color legend bar directly from the downloaded spectrogram.
   - Maps the legend gradient from bottom (`0`) to top (`1000`) and matches each plot pixel to its nearest color index using Euclidean distance in RGB/CIELAB space.

3. **Coordinate & Time Mapping (`extractor.py`):**
   - Crops the active Cartesian plot area (`0 Hz` at bottom to `40 Hz` at top).
   - Maps horizontal pixel columns to exact **UTC** timestamps (converting Tomsk's `UTC+7` axis to `UTC`).
   - Detects blackouts (station downtime) and full-white saturation (`whiteouts`) to populate `quality` metadata.

4. **Output & Containerization:**
   - Writes `latest_24h.json` atomically (write to `.tmp` then `os.replace`) to `/data/output/` so web servers never read partial files.
   - Optionally POSTs incremental slices to an ingestion webhook (`INGEST_WEBHOOK_URL`) when configured via environment variables.
   - Built as a minimal Python 3.12+ Docker image (`Pillow`, `numpy`, `httpx`) designed to run as an ephemeral scheduled job every 10–15 minutes.