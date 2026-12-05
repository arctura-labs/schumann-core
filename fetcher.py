"""Spectrogram image acquisition with HTTP timeouts, retry backoff, and checksum deduplication."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Callable, Literal

import httpx
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

StationSource = Literal["tomsk", "cumiana"]

DEFAULT_TOMSK_URLS: tuple[str, ...] = (
    "https://sos70.ru/provider.php?file=shm.jpg",
    "http://sosrff.tsu.ru/new/shm.jpg",
)

DEFAULT_CUMIANA_URLS: tuple[str, ...] = (
    "http://www.vlf.it/cumiana/last-shm.jpg",
    "http://www.vlf.it/cumiana/last_E_24h.jpg",
)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class StationFetchConfig:
    """Configuration for acquiring a spectrogram image from an upstream station."""

    source: StationSource
    urls: tuple[str, ...]

    @classmethod
    def default_tomsk(cls) -> StationFetchConfig:
        raw_urls = os.getenv("TOMSK_SPECTROGRAM_URLS", "").strip()
        urls = (
            tuple(u.strip() for u in raw_urls.split(",") if u.strip())
            if raw_urls
            else DEFAULT_TOMSK_URLS
        )
        return cls(source="tomsk", urls=urls)

    @classmethod
    def default_cumiana(cls) -> StationFetchConfig:
        raw_urls = os.getenv("CUMIANA_SPECTROGRAM_URLS", "").strip()
        urls = (
            tuple(u.strip() for u in raw_urls.split(",") if u.strip())
            if raw_urls
            else DEFAULT_CUMIANA_URLS
        )
        return cls(source="cumiana", urls=urls)


@dataclass(slots=True)
class FetchResult:
    """Result of fetching and decoding an upstream spectrogram image."""

    source: StationSource
    url: str
    image: Image.Image
    raw_bytes: bytes
    sha256: str
    fetched_at_utc: datetime
    unchanged: bool = False


class FetchError(RuntimeError):
    """Raised when spectrogram acquisition fails across all configured URLs and retries."""


def compute_sha256(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of raw image bytes."""
    return hashlib.sha256(data).hexdigest()


def load_fetch_state(state_path: Path | None) -> dict[str, str]:
    """Load persisted checksum state if available."""
    if state_path is None or not state_path.is_file():
        return {}
    try:
        content = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(content, dict):
            return {str(k): str(v) for k, v in content.items() if v is not None}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable state file %s: %s", state_path, exc)
    return {}


class SpectrogramFetcher:
    """HTTP client acquiring spectrogram images with retry backoff and checksum comparison."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        connect_timeout_seconds: float = 5.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        user_agent: str = "schumann-core/1.0 (+https://github.com/open-source/schumann-core)",
        sleep_fn: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.timeout = httpx.Timeout(
            timeout=timeout_seconds,
            connect=min(connect_timeout_seconds, timeout_seconds),
        )
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.headers = {
            "User-Agent": user_agent,
            "Accept": "image/png,image/jpeg,image/*;q=0.9,*/*;q=0.5",
            "Cache-Control": "no-cache",
        }
        self._sleep = sleep_fn
        self._transport = transport

    def _download_url(self, client: httpx.Client, url: str) -> bytes:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.get(url)
                if response.status_code in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"Retryable HTTP {response.status_code} from {url}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                if not response.content:
                    raise FetchError(f"Empty response body from {url}")
                return response.content
            except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError, FetchError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in RETRYABLE_STATUS_CODES
                ):
                    raise FetchError(
                        f"Non-retryable HTTP {exc.response.status_code} from {url}"
                    ) from exc

                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.backoff_base_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Fetch attempt %d/%d failed for %s (%s); retrying in %.2fs",
                        attempt,
                        self.max_retries,
                        url,
                        exc,
                        delay,
                    )
                    self._sleep(delay)

        raise FetchError(
            f"Exhausted {self.max_retries} attempts fetching {url}: {last_exc}"
        ) from last_exc

    @staticmethod
    def _decode_rgb_image(raw_bytes: bytes, url: str) -> Image.Image:
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.load()
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise FetchError(f"Invalid image payload from {url}: {exc}") from exc

    def fetch_station(
        self,
        config: StationFetchConfig,
        state_path: Path | None = None,
        output_path: Path | None = None,
    ) -> FetchResult:
        """Fetch spectrogram from a specific station across its mirror URLs."""
        if not config.urls:
            raise FetchError(f"No URLs configured for station '{config.source}'")

        state = load_fetch_state(state_path)
        output_exists = output_path is None or output_path.is_file()
        errors: list[str] = []

        with httpx.Client(
            timeout=self.timeout,
            headers=self.headers,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            for url in config.urls:
                try:
                    raw_bytes = self._download_url(client, url)
                    image = self._decode_rgb_image(raw_bytes, url)
                    digest = compute_sha256(raw_bytes)
                    unchanged = (
                        output_exists
                        and state.get("source") == config.source
                        and state.get("sha256") == digest
                    )
                    return FetchResult(
                        source=config.source,
                        url=url,
                        image=image,
                        raw_bytes=raw_bytes,
                        sha256=digest,
                        fetched_at_utc=datetime.now(timezone.utc),
                        unchanged=unchanged,
                    )
                except FetchError as exc:
                    logger.warning("Mirror %s failed for station '%s': %s", url, config.source, exc)
                    errors.append(str(exc))

        raise FetchError(
            f"All URLs failed for station '{config.source}': {'; '.join(errors)}"
        )

    def fetch_with_fallback(
        self,
        primary: StationFetchConfig | None = None,
        fallback: StationFetchConfig | None = None,
        state_path: Path | None = None,
        output_path: Path | None = None,
    ) -> FetchResult:
        """Fetch primary station (Tomsk) first, falling back to Cumiana on failure."""
        primary_cfg = primary or StationFetchConfig.default_tomsk()
        fallback_cfg = fallback or StationFetchConfig.default_cumiana()

        try:
            return self.fetch_station(primary_cfg, state_path=state_path, output_path=output_path)
        except FetchError as primary_exc:
            logger.warning(
                "Primary station '%s' unavailable (%s). Falling back to '%s'.",
                primary_cfg.source,
                primary_exc,
                fallback_cfg.source,
            )
            try:
                return self.fetch_station(
                    fallback_cfg,
                    state_path=state_path,
                    output_path=output_path,
                )
            except FetchError as fallback_exc:
                raise FetchError(
                    f"Both primary ({primary_cfg.source}) and fallback ({fallback_cfg.source}) "
                    f"stations failed. Primary: {primary_exc} | Fallback: {fallback_exc}"
                ) from fallback_exc
