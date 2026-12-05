"""Entrypoint for schumann-core: acquisition, calibration, UTC extraction, atomic output, and webhook."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image

from calibrator import ColorSpace, ColorbarCalibrator
from extractor import (
    CUMIANA_PROFILE,
    DEFAULT_PROFILES,
    TOMSK_PROFILE,
    SpectrogramExtractor,
    StationProfile,
    validate_dataset_contract,
)
from fetcher import (
    FetchError,
    FetchResult,
    SpectrogramFetcher,
    StationFetchConfig,
    StationSource,
    compute_sha256,
    load_fetch_state,
)

logger = logging.getLogger("schumann_core")


def write_json_atomic(target_path: Path, payload: dict[str, Any], compact: bool = True) -> None:
    """Atomically serialize payload to target_path via a same-directory .tmp file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if compact
        else json.dumps(payload, indent=2, ensure_ascii=False)
    )

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
        text=True,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_incremental_slice(
    dataset: dict[str, Any],
    last_ingested_timestamp_utc: str | None,
    overlap_slices: int = 2,
) -> dict[str, Any]:
    """Slice a full dataset down to newly observed timestamps while preserving DATA_CONTRACT.md."""
    if not last_ingested_timestamp_utc:
        return dataset

    timestamps: list[str] = dataset["timestamps_utc"]
    newer_indices = [idx for idx, ts in enumerate(timestamps) if ts > last_ingested_timestamp_utc]
    if not newer_indices:
        start_idx = max(0, len(timestamps) - max(1, overlap_slices))
    else:
        start_idx = max(0, newer_indices[0] - max(0, overlap_slices))

    if start_idx == 0:
        return dataset

    sliced: dict[str, Any] = {
        "schema_version": dataset["schema_version"],
        "source": dataset["source"],
        "station_timezone_original": dataset["station_timezone_original"],
        "generated_at_utc": dataset["generated_at_utc"],
        "frequency_axis_hz": dataset["frequency_axis_hz"],
        "timestamps_utc": timestamps[start_idx:],
        "intensities": dataset["intensities"][start_idx:],
        "harmonics": {
            mode: values[start_idx:] for mode, values in dataset["harmonics"].items()
        },
        "quality": dict(dataset["quality"]),
    }
    validate_dataset_contract(sliced)
    return sliced


def post_ingest_webhook(
    webhook_url: str,
    payload: dict[str, Any],
    auth_token: str = "",
    timeout_seconds: float = 10.0,
    max_retries: int = 3,
    backoff_base_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """POST incremental Schumann Resonance slices to an ingestion webhook with retry backoff."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    last_exc: Exception | None = None
    with httpx.Client(timeout=timeout_seconds, headers=headers, transport=transport) as client:
        for attempt in range(1, max_retries + 1):
            try:
                response = client.post(webhook_url, json=payload)
                if response.status_code in {408, 429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Retryable webhook HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                logger.info(
                    "Delivered %d timestamp slice(s) to ingestion webhook (%s)",
                    len(payload["timestamps_utc"]),
                    webhook_url,
                )
                return
            except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in {408, 429, 500, 502, 503, 504}
                ):
                    break
                if attempt < max_retries:
                    delay = backoff_base_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Webhook attempt %d/%d failed (%s); retrying in %.2fs",
                        attempt,
                        max_retries,
                        exc,
                        delay,
                    )
                    sleep_fn(delay)

    raise RuntimeError(f"Failed to deliver payload to webhook {webhook_url}: {last_exc}") from last_exc


def run_pipeline(
    output_dir: Path,
    output_filename: str = "latest_24h.json",
    fetcher: SpectrogramFetcher | None = None,
    extractor: SpectrogramExtractor | None = None,
    primary_fetch_config: StationFetchConfig | None = None,
    fallback_fetch_config: StationFetchConfig | None = None,
    profiles: dict[StationSource, StationProfile] | None = None,
    force: bool = False,
    webhook_url: str | None = None,
    webhook_token: str | None = None,
    webhook_transport: httpx.BaseTransport | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    reference_utc: datetime | None = None,
    input_image_path: Path | None = None,
    input_source: StationSource = "tomsk",
) -> dict[str, Any] | None:
    """Execute a complete fetch -> calibrate -> extract -> atomic write -> optional webhook cycle.

    Returns the written dataset dict, or None when skipped due to unchanged upstream checksum.
    """
    output_path = output_dir / output_filename
    state_path = output_dir / ".schumann_state.json"
    station_profiles = profiles or DEFAULT_PROFILES
    active_extractor = extractor or SpectrogramExtractor()

    resolved_webhook_url = (
        webhook_url if webhook_url is not None else os.getenv("INGEST_WEBHOOK_URL", "").strip()
    )
    resolved_webhook_token = (
        webhook_token
        if webhook_token is not None
        else os.getenv("INGEST_WEBHOOK_TOKEN", "").strip()
    )

    prior_state = load_fetch_state(state_path)
    webhook_already_ok = not resolved_webhook_url or prior_state.get("webhook_synced") == "true"
    multi_day_path = output_dir / "latest_72h.json"

    dataset: dict[str, Any] | None = None
    chosen_fetch: FetchResult | None = None

    if input_image_path is not None:
        raw_bytes = input_image_path.read_bytes()
        with Image.open(input_image_path) as img:
            img.load()
            rgb_img = img.convert("RGB")
        chosen_fetch = FetchResult(
            source=input_source,
            url=str(input_image_path),
            image=rgb_img,
            raw_bytes=raw_bytes,
            sha256=compute_sha256(raw_bytes),
            fetched_at_utc=reference_utc or datetime.now().astimezone(),
            unchanged=False,
        )
        dataset = active_extractor.extract(
            chosen_fetch.image,
            profile=station_profiles[input_source],
            reference_utc=reference_utc,
        )
    else:
        active_fetcher = fetcher or SpectrogramFetcher(sleep_fn=sleep_fn)
        primary_cfg = primary_fetch_config or StationFetchConfig.default_tomsk()
        fallback_cfg = fallback_fetch_config or StationFetchConfig.default_cumiana()

        primary_offline_dataset: dict[str, Any] | None = None
        primary_fetch_result: FetchResult | None = None

        # Step 1: Attempt primary station (Tomsk)
        try:
            primary_fetch_result = active_fetcher.fetch_station(
                primary_cfg,
                state_path=None if force else state_path,
                output_path=output_path,
            )
            primary_needs_multiday = (
                station_profiles[primary_fetch_result.source].canvas_total_hours
                > station_profiles[primary_fetch_result.source].window_hours
                and not multi_day_path.is_file()
            )
            if (
                primary_fetch_result.unchanged
                and not force
                and webhook_already_ok
                and not primary_needs_multiday
            ):
                logger.info(
                    "Upstream '%s' image unchanged (sha256=%s); skipping extraction.",
                    primary_fetch_result.source,
                    primary_fetch_result.sha256[:12],
                )
                return None

            candidate_dataset = active_extractor.extract(
                primary_fetch_result.image,
                profile=station_profiles[primary_fetch_result.source],
                reference_utc=reference_utc or primary_fetch_result.fetched_at_utc,
            )
            if candidate_dataset["quality"]["status"] != "offline":
                chosen_fetch = primary_fetch_result
                dataset = candidate_dataset
            else:
                logger.warning(
                    "Primary station '%s' extracted with status='offline' "
                    "(missing_columns=%d, saturation_ratio=%.4f). Triggering fallback to '%s'.",
                    primary_fetch_result.source,
                    candidate_dataset["quality"]["missing_columns"],
                    candidate_dataset["quality"]["saturation_ratio"],
                    fallback_cfg.source,
                )
                primary_offline_dataset = candidate_dataset
        except FetchError as primary_err:
            logger.warning(
                "Primary station '%s' acquisition failed (%s). Triggering fallback to '%s'.",
                primary_cfg.source,
                primary_err,
                fallback_cfg.source,
            )

        # Step 2: Attempt fallback station (Cumiana) if primary failed or reported offline
        if dataset is None:
            try:
                fallback_fetch = active_fetcher.fetch_station(
                    fallback_cfg,
                    state_path=None if force else state_path,
                    output_path=output_path,
                )
                if (
                    fallback_fetch.unchanged
                    and not force
                    and webhook_already_ok
                    and primary_offline_dataset is None
                ):
                    logger.info(
                        "Fallback '%s' image unchanged (sha256=%s); skipping extraction.",
                        fallback_fetch.source,
                        fallback_fetch.sha256[:12],
                    )
                    return None

                chosen_fetch = fallback_fetch
                dataset = active_extractor.extract(
                    fallback_fetch.image,
                    profile=station_profiles[fallback_fetch.source],
                    reference_utc=reference_utc or fallback_fetch.fetched_at_utc,
                )
            except FetchError as fallback_err:
                if primary_offline_dataset is not None and primary_fetch_result is not None:
                    logger.error(
                        "Fallback station '%s' also failed (%s); persisting primary offline snapshot.",
                        fallback_cfg.source,
                        fallback_err,
                    )
                    chosen_fetch = primary_fetch_result
                    dataset = primary_offline_dataset
                else:
                    raise FetchError(
                        f"Unable to acquire spectrogram from primary or fallback station: {fallback_err}"
                    ) from fallback_err

    assert dataset is not None and chosen_fetch is not None

    # Step 3: Atomically persist latest_24h.json (and latest_72h.json when multi-day canvas is available)
    write_json_atomic(output_path, dataset, compact=True)
    logger.info(
        "Wrote %s atomically (source=%s, quality=%s, timestamps=%d, bins=%d)",
        output_path,
        dataset["source"],
        dataset["quality"]["status"],
        len(dataset["timestamps_utc"]),
        len(dataset["frequency_axis_hz"]),
    )

    active_profile = station_profiles[chosen_fetch.source]
    full_canvas_dataset: dict[str, Any] | None = None
    multi_day_was_missing = not multi_day_path.is_file()
    if (
        active_profile.canvas_total_hours > active_profile.window_hours
        and dataset["quality"]["status"] != "offline"
    ):
        full_canvas_dataset = active_extractor.extract(
            chosen_fetch.image,
            profile=active_profile,
            reference_utc=reference_utc or chosen_fetch.fetched_at_utc,
            extract_full_canvas=True,
        )
        write_json_atomic(multi_day_path, full_canvas_dataset, compact=True)
        logger.info(
            "Wrote %s atomically (source=%s, timestamps=%d)",
            multi_day_path,
            full_canvas_dataset["source"],
            len(full_canvas_dataset["timestamps_utc"]),
        )

    # Step 4: Deliver incremental (or full multi-day bootstrap) slice webhook if configured
    webhook_synced = True
    last_ingested_ts = prior_state.get("last_ingested_timestamp_utc")
    if resolved_webhook_url:
        needs_full_backfill = (not last_ingested_ts) or force or multi_day_was_missing
        if needs_full_backfill and full_canvas_dataset is not None:
            slice_payload = full_canvas_dataset
        else:
            slice_payload = build_incremental_slice(dataset, last_ingested_ts)
        try:
            post_ingest_webhook(
                webhook_url=resolved_webhook_url,
                payload=slice_payload,
                auth_token=resolved_webhook_token,
                sleep_fn=sleep_fn,
                transport=webhook_transport,
            )
            last_ingested_ts = slice_payload["timestamps_utc"][-1]
        except Exception as exc:
            webhook_synced = False
            logger.error("Webhook delivery failed (local JSON already updated): %s", exc)

    # Step 5: Persist checksum state atomically
    new_state: dict[str, Any] = {
        "source": chosen_fetch.source,
        "sha256": chosen_fetch.sha256,
        "updated_at_utc": dataset["generated_at_utc"],
        "webhook_synced": "true" if webhook_synced else "false",
    }
    if last_ingested_ts:
        new_state["last_ingested_timestamp_utc"] = last_ingested_ts
    write_json_atomic(state_path, new_state, compact=True)

    return dataset


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Acquire, calibrate, and extract UTC-normalized Schumann Resonance datasets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.getenv("OUTPUT_DIR", "/data/output")),
        help="Directory where latest_24h.json is written atomically (default: /data/output).",
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        default=os.getenv("OUTPUT_FILENAME", "latest_24h.json"),
        help="Target JSON filename (default: latest_24h.json).",
    )
    parser.add_argument(
        "--color-space",
        choices=("cielab", "rgb"),
        default=os.getenv("COLOR_SPACE", "cielab"),
        help="Color space for Euclidean palette matching (default: cielab).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass SHA-256 checksum deduplication and reprocess upstream image.",
    )
    parser.add_argument(
        "--input-image",
        type=Path,
        default=None,
        help="Optional local spectrogram image path for offline extraction.",
    )
    parser.add_argument(
        "--source",
        choices=("tomsk", "cumiana"),
        default="tomsk",
        help="Station profile to apply when --input-image is provided.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)sZ %(levelname)s [%(name)s] %(message)s",
    )
    logging.Formatter.converter = time.gmtime

    args = _build_arg_parser().parse_args(argv)
    color_space: ColorSpace = args.color_space

    timeout_sec = float(os.getenv("HTTP_TIMEOUT_SECONDS", "15.0"))
    max_retries = int(os.getenv("HTTP_MAX_RETRIES", "3"))

    fetcher = SpectrogramFetcher(timeout_seconds=timeout_sec, max_retries=max_retries)
    calibrator = ColorbarCalibrator(color_space=color_space)
    extractor = SpectrogramExtractor(calibrator=calibrator)

    try:
        run_pipeline(
            output_dir=args.output_dir,
            output_filename=args.output_filename,
            fetcher=fetcher,
            extractor=extractor,
            force=args.force,
            input_image_path=args.input_image,
            input_source=args.source,
        )
        return 0
    except Exception as exc:
        logger.error("Pipeline execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
