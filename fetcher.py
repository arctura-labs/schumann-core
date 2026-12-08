"""Spectrogram image acquisition with HTTP timeouts, retry backoff, and checksum deduplication."""

from __future__ import annotations

import hashlib
import json
import logging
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

DEFAULT_USER_AGENT: str = "schumann-core/1.0.0"
MAX_DOWNLOAD_BYTES: int = 5 * 1024 * 1024
MAX_IMAGE_PIXELS: int = 4_000_000

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class StationFetchConfig:
    """Configuration for acquiring a spectrogram image from an upstream station."""

    source: StationSource
    urls: tuple[str, ...]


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
    """Raised when spectrogram acquisition fails across all configured URLs and retries.

    `reached` is True when at least one URL answered over HTTP (any status, body or redirect);
    False when every URL failed by transport or timeout. It is only set on the final error.
    """

    reached: bool = False


class ResponseTooLargeError(FetchError):
    """Raised when an upstream response exceeds the download size cap (never retried)."""


class DownloadTimeoutError(FetchError):
    """The whole download (all attempts) exceeded its total time budget."""


class InsecureURLError(FetchError):
    """Raised when a request (including a redirect hop) is not HTTPS (never retried)."""


def _require_https(request: httpx.Request) -> None:
    if request.url.scheme != "https":
        raise InsecureURLError(f"Refusing non-HTTPS request to {request.url}")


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


def decode_rgb_image(raw_bytes: bytes, origin: str) -> Image.Image:
    """Decode image bytes by magic number (Content-Type is ignored) with a pixel-count cap."""
    try:
        # Only the formats real sources use; other Pillow parsers stay unreachable.
        with Image.open(BytesIO(raw_bytes), formats=("JPEG", "PNG")) as img:
            # Image.open only parses the header, so the cap runs before pixels are decoded.
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise FetchError(f"Image from {origin} is too large: {img.width}x{img.height}")
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise FetchError(f"Invalid image payload from {origin}: {exc}") from exc


class SpectrogramFetcher:
    """HTTP client acquiring spectrogram images with retry backoff and checksum comparison."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        total_timeout_seconds: float = 60.0,
        connect_timeout_seconds: float = 5.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        user_agent: str = DEFAULT_USER_AGENT,
        max_download_bytes: int = MAX_DOWNLOAD_BYTES,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.timeout = httpx.Timeout(
            timeout=timeout_seconds,
            connect=min(connect_timeout_seconds, timeout_seconds),
        )
        self.total_timeout_seconds = total_timeout_seconds
        self.max_retries = max_retries
        self.max_download_bytes = max_download_bytes
        self.backoff_base_seconds = backoff_base_seconds
        self.headers = {
            "User-Agent": user_agent,
            "Accept": "image/png,image/jpeg,image/*;q=0.9,*/*;q=0.5",
            "Cache-Control": "no-cache",
            # Keeps the byte cap meaningful: no transparent decompression of the body.
            "Accept-Encoding": "identity",
        }
        self._sleep = sleep_fn
        self._clock = clock
        self._transport = transport

    def _download_url(self, client: httpx.Client, url: str) -> bytes:
        last_exc: Exception | None = None
        # httpx timeouts are per read; this caps the whole download, retries included.
        deadline = self._clock() + self.total_timeout_seconds
        for attempt in range(1, self.max_retries + 1):
            if self._clock() > deadline:
                raise DownloadTimeoutError(f"Download from {url} exceeded {self.total_timeout_seconds:.0f}s")
            try:
                with client.stream("GET", url) as response:
                    if response.status_code in RETRYABLE_STATUS_CODES:
                        raise httpx.HTTPStatusError(
                            f"Retryable HTTP {response.status_code} from {url}",
                            request=response.request,
                            response=response,
                        )
                    response.raise_for_status()
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if self._clock() > deadline:
                            raise DownloadTimeoutError(
                                f"Download from {url} exceeded {self.total_timeout_seconds:.0f}s"
                            )
                        if len(body) > self.max_download_bytes:
                            raise ResponseTooLargeError(
                                f"Response from {url} exceeds {self.max_download_bytes} bytes"
                            )
                if not body:
                    raise FetchError(f"Empty response body from {url}")
                return bytes(body)
            except (ResponseTooLargeError, DownloadTimeoutError, InsecureURLError):
                raise
            except httpx.TooManyRedirects as exc:
                raise FetchError(f"Too many redirects fetching {url}") from exc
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

    def fetch_station(
        self,
        config: StationFetchConfig,
        state_path: Path | None = None,
        output_path: Path | None = None,
    ) -> FetchResult:
        """Fetch the spectrogram from the first configured URL that returns a valid image."""
        if not config.urls:
            raise FetchError(f"No URLs configured for station '{config.source}'")

        state = load_fetch_state(state_path)
        output_exists = output_path is None or output_path.is_file()
        errors: list[str] = []
        reached = False

        with httpx.Client(
            timeout=self.timeout,
            headers=self.headers,
            follow_redirects=True,
            max_redirects=3,
            event_hooks={"request": [_require_https]},
            transport=self._transport,
        ) as client:
            for url in config.urls:
                try:
                    raw_bytes = self._download_url(client, url)
                    image = decode_rgb_image(raw_bytes, url)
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
                    # shortcut: with mixed attempts on one URL only the last cause counts (e.g. 503 then ConnectError = unreached).
                    reached = reached or not (
                        isinstance(exc, DownloadTimeoutError) or isinstance(exc.__cause__, httpx.TransportError)
                    )

        final = FetchError(f"All URLs failed for station '{config.source}': {'; '.join(errors)}")
        final.reached = reached
        raise final
