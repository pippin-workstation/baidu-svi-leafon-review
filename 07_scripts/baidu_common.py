"""Rate-limited Baidu public endpoint client with retries and safety stops."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import requests

BASE_URL = "https://mapsv0.bdimg.com/"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://map.baidu.com/",
}


class InterfaceFormatError(RuntimeError):
    """The public endpoint returned an unexpected schema."""


class CircuitOpenError(RuntimeError):
    """The rolling five-minute request error rate exceeded 20 percent."""


class TokenBucket:
    def __init__(self, rate_per_second: float) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self.rate = float(rate_per_second)
        self.capacity = max(1.0, self.rate)
        self.tokens = self.capacity
        self.updated = time.monotonic()
        self.condition = threading.Condition()

    def consume(self) -> None:
        with self.condition:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                self.condition.wait((1.0 - self.tokens) / self.rate)


@dataclass
class RequestStats:
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    bytes_received: int = 0

    @property
    def error_rate(self) -> float:
        return self.failures / self.attempts if self.attempts else 0.0


class BaiduClient:
    def __init__(
        self,
        rate: float = 5.0,
        concurrency: int = 4,
        timeout: float = 25.0,
        max_retries: int = 4,
        logger: logging.Logger | None = None,
    ) -> None:
        self.bucket = TokenBucket(rate)
        self.semaphore = threading.BoundedSemaphore(concurrency)
        self.timeout = timeout
        self.max_retries = max_retries
        self.logger = logger or logging.getLogger(__name__)
        self.local = threading.local()
        self.stats = RequestStats()
        self.stats_lock = threading.Lock()
        self.history: deque[tuple[float, bool]] = deque()

    def _session(self) -> requests.Session:
        session = getattr(self.local, "session", None)
        if session is None:
            session = requests.Session()
            session.trust_env = False
            session.headers.update(HEADERS)
            self.local.session = session
        return session

    def _check_circuit(self) -> None:
        now = time.monotonic()
        while self.history and now - self.history[0][0] > 300.0:
            self.history.popleft()
        if not self.history:
            return
        span = now - self.history[0][0]
        errors = sum(not ok for _, ok in self.history)
        rate = errors / len(self.history)
        if span >= 300.0 and len(self.history) >= 20 and rate > 0.20:
            message = (
                f"Automatic stop: rolling five-minute error rate {rate:.1%} "
                f"exceeded 20% across {len(self.history)} requests."
            )
            self.logger.error(message)
            raise CircuitOpenError(message)

    def _record(self, ok: bool, byte_count: int = 0) -> None:
        with self.stats_lock:
            self.stats.attempts += 1
            if ok:
                self.stats.successes += 1
            else:
                self.stats.failures += 1
            self.stats.bytes_received += byte_count
            self.history.append((time.monotonic(), ok))
            self._check_circuit()

    def request_bytes(self, params: dict[str, Any]) -> bytes:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            with self.semaphore:
                self.bucket.consume()
                try:
                    response = self._session().get(BASE_URL, params=params, timeout=self.timeout)
                    if response.status_code == 403:
                        self._record(False)
                        raise InterfaceFormatError(
                            "HTTP 403 received; stopping without any bypass attempt."
                        )
                    response.raise_for_status()
                    payload = response.content
                    self._record(True, len(payload))
                    return payload
                except InterfaceFormatError:
                    raise
                except requests.RequestException as exc:
                    last_error = exc
                    self._record(False)
                    self.logger.warning(
                        "Request attempt %d/%d failed for %s: %s",
                        attempt + 1, self.max_retries + 1, params.get("qt"), exc,
                    )
            if attempt < self.max_retries:
                time.sleep(min(60.0, 2.0 ** attempt))
        raise RuntimeError(f"Request failed after retries: {params}: {last_error}")

    def request_json(self, params: dict[str, Any]) -> dict[str, Any]:
        payload = self.request_bytes(params)
        try:
            value = json.loads(payload.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InterfaceFormatError(f"Expected JSON for {params}, got invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise InterfaceFormatError(f"Expected a JSON object for {params}, got {type(value).__name__}")
        return value

    def qsdata(self, mcx: float, mcy: float) -> dict[str, Any]:
        return self.request_json({
            "qt": "qsdata", "x": f"{mcx:.6f}", "y": f"{mcy:.6f}",
            "l": 17, "action": 0, "mode": "day",
        })

    def sdata(self, pid: str) -> dict[str, Any]:
        return self.request_json({"qt": "sdata", "sid": pid})

    def tile(self, pid: str, row: int, col: int, z: int = 4) -> bytes:
        return self.request_bytes({"qt": "pdata", "sid": pid, "pos": f"{row}_{col}", "z": z})
