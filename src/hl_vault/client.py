"""Async HTTP client for Hyperliquid endpoints with bounded concurrency + adaptive rate limiting + retries."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

log = logging.getLogger(__name__)

STATS_DATA_URL = "https://stats-data.hyperliquid.xyz/Mainnet/vaults"
INFO_URL = "https://api.hyperliquid.xyz/info"

# Start aggressively — Hyperliquid documents 1,200 weight/min (~1 call/s for
# vaultDetails) but the real limit is often more generous. The bucket auto-tunes
# downward on 429 (multiplicative decrease) and recovers slowly on sustained
# success (additive increase), so we converge to whatever the API actually allows.
DEFAULT_INITIAL_RATE = 8.0     # calls/sec; gets cut on first 429
DEFAULT_MIN_RATE = 0.5         # never throttle below this
DEFAULT_MAX_RATE = 12.0        # never grow above this
DEFAULT_BURST = 30
DEFAULT_RECOVERY_SUCCESSES = 30  # +0.25/sec rate increase every N successes

_RETRY_EXCEPTIONS = (httpx.HTTPStatusError, httpx.TransportError, httpx.TimeoutException)


class AsyncTokenBucket:
    """Coroutine-safe token bucket with AIMD rate adaptation.

    Refills at `rate` tokens/sec up to `burst`. `acquire()` blocks (cooperatively)
    until a token is available. `on_throttle()` halves the rate (multiplicative
    decrease); `on_success()` slowly grows it back (additive increase). Net effect:
    the bucket converges to whatever sustained rate the API actually allows,
    without having to know the limit ahead of time.
    """

    def __init__(
        self,
        *,
        rate_per_sec: float,
        burst: int,
        min_rate_per_sec: float = DEFAULT_MIN_RATE,
        max_rate_per_sec: float = DEFAULT_MAX_RATE,
        recovery_successes: int = DEFAULT_RECOVERY_SUCCESSES,
        recovery_step: float = 0.25,
    ) -> None:
        self.rate = rate_per_sec
        self.min_rate = min_rate_per_sec
        self.max_rate = max_rate_per_sec
        self.burst = float(burst)
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()
        self._recovery_threshold = recovery_successes
        self._recovery_step = recovery_step
        self._consecutive_ok = 0

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
                self._last_refill = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_seconds = (1.0 - self._tokens) / self.rate
            await asyncio.sleep(wait_seconds)

    def on_throttle(self) -> None:
        """Server told us to slow down — halve the rate (floored at min_rate)."""
        new_rate = max(self.min_rate, self.rate * 0.5)
        if new_rate < self.rate:
            log.warning(
                "Rate-limited — bucket reduced from %.2f → %.2f calls/sec", self.rate, new_rate
            )
        self.rate = new_rate
        self._consecutive_ok = 0

    def on_success(self) -> None:
        """Request succeeded — bump consecutive count and maybe AIMD-grow."""
        self._consecutive_ok += 1
        if self._consecutive_ok >= self._recovery_threshold:
            self._consecutive_ok = 0
            new_rate = min(self.max_rate, self.rate + self._recovery_step)
            if new_rate > self.rate:
                log.debug(
                    "AIMD recovery — bucket grew from %.2f → %.2f calls/sec",
                    self.rate,
                    new_rate,
                )
                self.rate = new_rate


class HyperliquidClient:
    """Async wrapper around httpx with semaphore + adaptive token-bucket rate limit + retries.

    Use as an async context manager so the underlying httpx client closes cleanly.

    Tuning notes:
    - `concurrency` sets the max in-flight HTTP requests.
    - The bucket starts at `rate_per_sec` and adjusts itself based on 429s — no
      need to know Hyperliquid's true limit upfront.
    """

    def __init__(
        self,
        *,
        concurrency: int = 8,
        timeout_seconds: float = 30.0,
        rate_per_sec: float = DEFAULT_INITIAL_RATE,
        burst: int = DEFAULT_BURST,
        min_rate_per_sec: float = DEFAULT_MIN_RATE,
        max_rate_per_sec: float = DEFAULT_MAX_RATE,
    ) -> None:
        self._semaphore = asyncio.Semaphore(concurrency)
        self._bucket = AsyncTokenBucket(
            rate_per_sec=rate_per_sec,
            burst=burst,
            min_rate_per_sec=min_rate_per_sec,
            max_rate_per_sec=max_rate_per_sec,
        )
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            headers={"User-Agent": "hl-vault/0.1 (research POC)"},
        )

    async def __aenter__(self) -> HyperliquidClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self._client.aclose()

    async def _request_with_retry(
        self, method: str, url: str, *, json_payload: dict | None = None
    ) -> Any:
        """One request through the bucket + semaphore, with retry on rate-limit/transport errors.

        On 429 we (a) call `bucket.on_throttle()` to AIMD-decrease the rate, (b)
        honor `Retry-After` if present, then (c) let tenacity retry with its
        independent exp backoff. On success we call `bucket.on_success()` so the
        bucket recovers over time.
        """
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(10),
            wait=wait_random_exponential(multiplier=1.0, min=2.0, max=60.0),
            retry=retry_if_exception_type(_RETRY_EXCEPTIONS),
            reraise=True,
        ):
            with attempt:
                await self._bucket.acquire()
                async with self._semaphore:
                    if method == "GET":
                        resp = await self._client.get(url)
                    else:
                        resp = await self._client.post(url, json=json_payload)

                    if resp.status_code == 429:
                        self._bucket.on_throttle()
                        retry_after = resp.headers.get("retry-after")
                        if retry_after:
                            try:
                                delay = float(retry_after)
                                log.warning(
                                    "429 — server requested Retry-After=%ss", delay
                                )
                                await asyncio.sleep(min(delay, 60.0))
                            except ValueError:
                                pass

                    resp.raise_for_status()
                    self._bucket.on_success()
                    return resp.json()
        raise RuntimeError("unreachable — tenacity reraises")

    async def fetch_vaults_summary(self) -> list[dict[str, Any]]:
        """GET the canonical vault list from stats-data."""
        return await self._request_with_retry("GET", STATS_DATA_URL)  # type: ignore[no-any-return]

    async def fetch_vault_details(self, vault_address: str) -> dict[str, Any]:
        """POST /info with vaultDetails for a single vault."""
        return await self._request_with_retry(
            "POST", INFO_URL, json_payload={"type": "vaultDetails", "vaultAddress": vault_address}
        )  # type: ignore[no-any-return]

    async def fetch_clearinghouse_state(self, user_address: str) -> dict[str, Any]:
        """POST /info with clearinghouseState — returns current positions + margin summary.

        Same weight class as vaultDetails on Hyperliquid's rate limit.
        """
        return await self._request_with_retry(
            "POST", INFO_URL, json_payload={"type": "clearinghouseState", "user": user_address}
        )  # type: ignore[no-any-return]

    @property
    def current_rate(self) -> float:
        """Current effective rate-limit setting (calls/sec) — for diagnostics."""
        return self._bucket.rate
