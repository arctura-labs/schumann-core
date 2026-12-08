"""Entrypoint for schumann-core: acquisition, calibration, UTC extraction, atomic output, and webhook."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from calibrator import ColorSpace, ColorbarCalibrator
from extractor import (
    DEFAULT_PROFILE_PATH,
    LayoutError,
    SpectrogramExtractor,
    StaleSourceError,
    StationProfile,
    load_profile,
    validate_dataset_contract,
)
from fetcher import (
    DEFAULT_USER_AGENT,
    RETRYABLE_STATUS_CODES,
    FetchError,
    FetchResult,
    SpectrogramFetcher,
    StationFetchConfig,
    compute_sha256,
    decode_rgb_image,
    load_fetch_state,
)

logger = logging.getLogger("schumann_core")

JOB_TIMEOUT_SECONDS = 300
FULL_SYNC_INTERVAL = timedelta(hours=24)
WEBHOOK_CHUNK_TIMESTAMPS = 288  # ~0.5 MB per POST
RUN_STATUS_FILENAME = "run_status.json"
RUN_STATUS_SCHEMA_VERSION = "1"
RUN_STATUS_MAX_BYTES = 4096
RUN_OUTCOMES = frozenset(
    {
        "processed",
        "unchanged",
        "source_stale",
        "fetch_rejected",
        "fetch_unreachable",
        "layout_error",
        "webhook_error",
        "error",
    }
)
EXIT_SOURCE_STALE = 3


class JobTimeout(BaseException):
    """Job-wide deadline; a BaseException so httpx/OSError handlers cannot swallow it."""


def _on_job_timeout(signum: int, frame: Any) -> None:
    raise JobTimeout(f"Job exceeded {JOB_TIMEOUT_SECONDS}s")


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


def _parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp; naive or malformed values raise ValueError."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp without time zone: {value!r}")
    return parsed


def build_incremental_slice(
    dataset: dict[str, Any],
    last_ingested_timestamp_utc: str | None,
    overlap_slices: int = 2,
) -> dict[str, Any]:
    """Slice a full dataset down to newly observed timestamps while preserving the payload format (see README)."""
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
    return _slice_dataset(dataset, start_idx)


def _slice_dataset(dataset: dict[str, Any], start: int, end: int | None = None) -> dict[str, Any]:
    sliced: dict[str, Any] = {
        "schema_version": dataset["schema_version"],
        "source": dataset["source"],
        "station_timezone_original": dataset["station_timezone_original"],
        "generated_at_utc": dataset["generated_at_utc"],
        "frequency_axis_hz": dataset["frequency_axis_hz"],
        "timestamps_utc": dataset["timestamps_utc"][start:end],
        "intensities": dataset["intensities"][start:end],
        "harmonics": {mode: values[start:end] for mode, values in dataset["harmonics"].items()},
        "quality": dict(dataset["quality"]),
    }
    validate_dataset_contract(sliced)
    return sliced


class WebhookError(RuntimeError):
    """Raised when the ingestion webhook rejects or never acknowledges a payload."""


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
                if response.status_code in RETRYABLE_STATUS_CODES:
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
                    and exc.response.status_code not in RETRYABLE_STATUS_CODES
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

    detail = str(last_exc)
    if isinstance(last_exc, httpx.HTTPStatusError):
        detail = f"HTTP {last_exc.response.status_code}: {last_exc.response.text[:300]!r}"
    raise WebhookError(f"Failed to deliver payload to webhook {webhook_url}: {detail}") from last_exc


def _full_sync_due(state: dict[str, Any], now_utc: datetime) -> bool:
    try:
        return now_utc - _parse_utc(state["last_full_sync_utc"]) >= FULL_SYNC_INTERVAL
    except (KeyError, ValueError):
        return True


def run_pipeline(
    output_dir: Path,
    profile: StationProfile,
    output_filename: str = "latest_24h.json",
    fetcher: SpectrogramFetcher | None = None,
    extractor: SpectrogramExtractor | None = None,
    force: bool = False,
    webhook_url: str | None = None,
    webhook_token: str | None = None,
    webhook_transport: httpx.BaseTransport | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    reference_utc: datetime | None = None,
    input_image_path: Path | None = None,
) -> dict[str, Any] | None:
    """Execute a complete fetch -> validate -> extract -> atomic write -> optional webhook cycle.

    Returns the written 24h dataset, or None when skipped because the upstream image is unchanged.
    Layout/date errors raise before anything is written. Stale or frozen data is written with
    status "offline" and is never ingested; other datasets (even "offline" because of gaps or
    saturation) are ingested incrementally from the full canvas. Raises WebhookError (after writing outputs and state)
    when the webhook fails.
    """
    output_path = output_dir / output_filename
    state_path = output_dir / ".schumann_state.json"
    multi_day_path = output_dir / "latest_72h.json"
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

    if input_image_path is not None:
        raw_bytes = input_image_path.read_bytes()
        fetch = FetchResult(
            source=profile.source,
            url=str(input_image_path),
            image=decode_rgb_image(raw_bytes, str(input_image_path)),
            raw_bytes=raw_bytes,
            sha256=compute_sha256(raw_bytes),
            fetched_at_utc=datetime.now(timezone.utc),
        )
    else:
        fetch = (fetcher or SpectrogramFetcher(sleep_fn=sleep_fn)).fetch_station(
            StationFetchConfig(source=profile.source, urls=profile.urls),
            state_path=None if force else state_path,
            output_path=output_path,
        )

    now_utc = reference_utc or fetch.fetched_at_utc
    max_staleness = timedelta(minutes=profile.max_staleness_minutes)
    first_seen = now_utc
    if prior_state.get("sha256") == fetch.sha256 and prior_state.get("sha256_first_seen_utc"):
        try:
            first_seen = _parse_utc(prior_state["sha256_first_seen_utc"])
        except ValueError:
            logger.warning(
                "Ignoring malformed sha256_first_seen_utc %r in state; restarting the clock.",
                prior_state["sha256_first_seen_utc"],
            )
    frozen = now_utc - first_seen > max_staleness

    if fetch.unchanged and not force and webhook_already_ok and multi_day_path.is_file() and not frozen:
        logger.info(
            "Upstream '%s' image unchanged (sha256=%s, url=%s); skipping extraction.",
            fetch.source,
            fetch.sha256[:12],
            fetch.url,
        )
        return None

    # Extract both windows before writing anything, so a validation error leaves outputs untouched.
    dataset = active_extractor.extract(fetch.image, profile=profile, reference_utc=now_utc)
    full_canvas_dataset = active_extractor.extract(
        fetch.image, profile=profile, reference_utc=now_utc, extract_full_canvas=True
    )
    if frozen:
        logger.warning(
            "Upstream image unchanged since %s (> %d min); publishing offline.",
            prior_state.get("sha256_first_seen_utc"),
            profile.max_staleness_minutes,
        )
        dataset["quality"]["status"] = "offline"
        full_canvas_dataset["quality"]["status"] = "offline"

    multi_day_was_missing = not multi_day_path.is_file()
    for path, payload in ((output_path, dataset), (multi_day_path, full_canvas_dataset)):
        write_json_atomic(path, payload, compact=True)
        logger.info(
            "Wrote %s atomically (source=%s, url=%s, quality=%s, timestamps=%d, last=%s)",
            path,
            payload["source"],
            fetch.url,
            payload["quality"]["status"],
            len(payload["timestamps_utc"]),
            payload["timestamps_utc"][-1],
        )

    webhook_error: WebhookError | None = None
    last_full_sync = prior_state.get("last_full_sync_utc")
    last_ingested_ts = prior_state.get("last_ingested_timestamp_utc")
    # Only stale or frozen data is withheld; gaps and saturation still leave real measurements.
    data_end_utc = _parse_utc(full_canvas_dataset["timestamps_utc"][-1])
    stale = frozen or now_utc - data_end_utc > max_staleness
    webhook_attempted = False
    if resolved_webhook_url and stale:
        logger.warning("Data ends at %s (stale or frozen upstream); nothing ingested.", data_end_utc)
    elif resolved_webhook_url:
        # Daily full resend: the upsert replaces nulls under the logo and columns the source filled late.
        needs_full_backfill = (
            (not last_ingested_ts) or force or multi_day_was_missing or _full_sync_due(prior_state, now_utc)
        )
        slice_payload = (
            full_canvas_dataset
            if needs_full_backfill
            else build_incremental_slice(full_canvas_dataset, last_ingested_ts)
        )
        webhook_attempted = True
        try:
            # Small bodies stay under proxy limits, and each accepted chunk is kept if a later one fails.
            for start in range(0, len(slice_payload["timestamps_utc"]), WEBHOOK_CHUNK_TIMESTAMPS):
                chunk = _slice_dataset(slice_payload, start, start + WEBHOOK_CHUNK_TIMESTAMPS)
                post_ingest_webhook(
                    webhook_url=resolved_webhook_url,
                    payload=chunk,
                    auth_token=resolved_webhook_token,
                    sleep_fn=sleep_fn,
                    transport=webhook_transport,
                )
                last_ingested_ts = max(last_ingested_ts or "", chunk["timestamps_utc"][-1])
            if needs_full_backfill:
                last_full_sync = now_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except WebhookError as exc:
            webhook_error = exc
            logger.error("Webhook delivery failed (local JSON already updated): %s", exc)

    new_state: dict[str, Any] = {
        "source": fetch.source,
        "url": fetch.url,
        "sha256": fetch.sha256,
        "sha256_first_seen_utc": first_seen.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_at_utc": dataset["generated_at_utc"],
        "last_data_end_utc": full_canvas_dataset["timestamps_utc"][-1],
        "webhook_synced": (
            ("false" if webhook_error else "true")
            if webhook_attempted
            else prior_state.get("webhook_synced", "true")
        ),
    }
    if last_full_sync:
        new_state["last_full_sync_utc"] = last_full_sync
    if last_ingested_ts:
        new_state["last_ingested_timestamp_utc"] = last_ingested_ts
    write_json_atomic(state_path, new_state, compact=True)

    if webhook_error is not None:
        raise webhook_error
    return dataset


def _read_previous_run_status(path: Path) -> dict[str, Any] | None:
    """Previous run_status.json normalized, or None when missing or unusable (then the history restarts).

    The file is only a history hint, so any problem with it counts as unreadable. Special files are
    refused before opening: the job alarm is already cleared when this runs.
    """
    if not path.is_symlink() and not path.exists():
        return None
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("not a regular file")
        with path.open("rb") as handle:
            raw = handle.read(RUN_STATUS_MAX_BYTES + 1)
        if len(raw) > RUN_STATUS_MAX_BYTES:
            raise ValueError(f"larger than {RUN_STATUS_MAX_BYTES} bytes")
        previous = json.loads(raw)
        if previous["outcome"] not in RUN_OUTCOMES:
            raise ValueError(f"unknown outcome {previous['outcome']!r}")
        since = _parse_utc(previous["outcome_since_utc"]).astimezone(timezone.utc)
        before = previous.get("previous_outcome")
        return {
            "outcome": previous["outcome"],
            "outcome_since_utc": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "previous_outcome": before if isinstance(before, str) and before in RUN_OUTCOMES else None,
        }
    except Exception as exc:
        logger.warning("Ignoring unreadable %s: %s", path, exc)
        return None


def record_run_status(output_dir: Path, source: str, outcome: str, now_utc: datetime) -> None:
    """Write run_status.json: facts about this run only. Failing to write never changes the exit code."""
    path = output_dir / RUN_STATUS_FILENAME
    stamp = now_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        previous = _read_previous_run_status(path)
        if previous and previous["outcome"] == outcome:
            since, previous_outcome = previous["outcome_since_utc"], previous["previous_outcome"]
        else:
            since, previous_outcome = stamp, previous["outcome"] if previous else None
        write_json_atomic(
            path,
            {
                "schema_version": RUN_STATUS_SCHEMA_VERSION,
                "source": source,
                "finished_at_utc": stamp,
                "outcome": outcome,
                "outcome_since_utc": since,
                "previous_outcome": previous_outcome,
            },
        )
    except Exception as exc:
        logger.warning("Could not write %s: %s", path, exc)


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
        "--profile",
        type=Path,
        default=Path(os.getenv("STATION_PROFILE", str(DEFAULT_PROFILE_PATH))),
        help="Station profile TOML (default: profiles/tomsk-sos70.toml).",
    )
    return parser


def main(
    argv: list[str] | None = None,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> int:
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

    fetcher = SpectrogramFetcher(
        timeout_seconds=timeout_sec,
        max_retries=max_retries,
        user_agent=os.getenv("USER_AGENT", "").strip() or DEFAULT_USER_AGENT,
    )
    calibrator = ColorbarCalibrator(color_space=color_space)
    extractor = SpectrogramExtractor(calibrator=calibrator)

    if hasattr(signal, "SIGALRM"):  # shortcut: no job limit on Windows, the job runs in Docker/Linux
        signal.signal(signal.SIGALRM, _on_job_timeout)
        signal.alarm(JOB_TIMEOUT_SECONDS)
    outcome, code, source = "error", 1, None
    try:
        profile = load_profile(args.profile)
        source = profile.source
        result = run_pipeline(
            output_dir=args.output_dir,
            profile=profile,
            output_filename=args.output_filename,
            fetcher=fetcher,
            extractor=extractor,
            force=args.force,
            input_image_path=args.input_image,
        )
        outcome, code = ("processed" if result is not None else "unchanged"), 0
    except StaleSourceError as exc:
        logger.warning("Source is not publishing new data: %s", exc)
        outcome, code = "source_stale", EXIT_SOURCE_STALE
    except Exception as exc:
        logger.exception("Pipeline execution failed: %s", exc)
        if isinstance(exc, LayoutError):
            outcome = "layout_error"
        elif isinstance(exc, WebhookError):
            outcome = "webhook_error"
        elif isinstance(exc, FetchError):
            outcome = "fetch_rejected" if exc.reached else "fetch_unreachable"
    except JobTimeout as exc:
        logger.error("Pipeline aborted: %s", exc)
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        if source is not None:  # without a loaded profile there is no station to report
            record_run_status(args.output_dir, source, outcome, now_fn())
    return code


if __name__ == "__main__":
    sys.exit(main())
