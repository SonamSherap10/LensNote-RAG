"""
Monitoring utilities for the LensNote RAG application.

Provides:
- Structured JSON logging.
- Prometheus metrics (requests, errors, latency histogram, tokens, cache).
- Request duration measurement.
"""

import json
import logging

from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    make_asgi_app,
)


# =========================================================
# 1. STRUCTURED JSON LOGGING (unchanged)
# =========================================================


class JSONFormatter(logging.Formatter):
    """Convert Python log records into structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "module": record.module,
            "function": record.funcName,
        }

        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            log_data.update(extra_data)

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data, default=str)


def get_logger(name: str = "lensnote") -> logging.Logger:
    """Create or retrieve a structured JSON logger (no duplicate handlers)."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


logger = get_logger()


# =========================================================
# 2. PROMETHEUS METRICS COLLECTOR
# =========================================================

# LLM calls are slow, so the buckets reach up to 60 seconds.
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60)


class MetricsCollector:
    """
    Record application metrics using prometheus-client.

    The public method record_request(...) has the same signature
    as before, so existing call sites do not change.
    """

    def __init__(self) -> None:
        # Own registry: avoids "Duplicated timeseries" errors when the
        # module is reloaded (uvicorn --reload, tests) and keeps
        # default Python/process metrics out unless you want them.
        self.registry = CollectorRegistry()

        self._requests = Counter(
            "lensnote_requests",
            "Total requests handled.",
            registry=self.registry,
        )
        self._errors = Counter(
            "lensnote_errors",
            "Total requests that ended in an error.",
            registry=self.registry,
        )
        self._latency = Histogram(
            "lensnote_request_latency_seconds",
            "Request latency in seconds.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self._tokens = Counter(
            "lensnote_llm_tokens",
            "LLM tokens used.",
            ["direction"],  # "input" or "output"
            registry=self.registry,
        )
        self._cache = Counter(
            "lensnote_cache_lookups",
            "Cache lookups by result.",
            ["result"],  # "hit" or "miss"
            registry=self.registry,
        )

        # Create labelled series up front so they show 0 instead of
        # being missing until the first event.
        for direction in ("input", "output"):
            self._tokens.labels(direction=direction)
        for result in ("hit", "miss"):
            self._cache.labels(result=result)

    def record_request(
        self,
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: bool = False,
        cache_hit: bool | None = None,
    ) -> None:
        """
        Record metrics for one completed request.

        cache_hit: True = hit, False = miss, None = not supplied.
        """
        if latency_ms < 0:
            raise ValueError("Latency cannot be negative.")
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts cannot be negative.")

        self._requests.inc()
        self._latency.observe(latency_ms / 1000.0)  # ms -> seconds

        if input_tokens:
            self._tokens.labels(direction="input").inc(input_tokens)
        if output_tokens:
            self._tokens.labels(direction="output").inc(output_tokens)

        if error:
            self._errors.inc()

        if cache_hit is True:
            self._cache.labels(result="hit").inc()
        elif cache_hit is False:
            self._cache.labels(result="miss").inc()

    def _value(self, sample: str, labels: dict | None = None) -> float:
        """Read one current value back from the registry."""
        return self.registry.get_sample_value(sample, labels or {}) or 0.0

    @property
    def summary(self) -> dict[str, Any]:
        """
        Human-friendly JSON summary (numbers, not strings).
        Prometheus itself reads /metrics, not this.
        """
        requests = self._value("lensnote_requests_total")
        errors = self._value("lensnote_errors_total")
        lat_sum = self._value("lensnote_request_latency_seconds_sum")
        lat_count = self._value("lensnote_request_latency_seconds_count")
        hits = self._value("lensnote_cache_lookups_total", {"result": "hit"})
        misses = self._value("lensnote_cache_lookups_total", {"result": "miss"})
        tok_in = self._value("lensnote_llm_tokens_total", {"direction": "input"})
        tok_out = self._value("lensnote_llm_tokens_total", {"direction": "output"})

        cache_total = hits + misses

        return {
            "total_requests": int(requests),
            "total_errors": int(errors),
            "error_rate": round(errors / requests, 4) if requests else 0.0,
            "avg_latency_ms": round(lat_sum / lat_count * 1000, 2) if lat_count else 0.0,
            "cache_hits": int(hits),
            "cache_misses": int(misses),
            "cache_hit_rate": round(hits / cache_total, 4) if cache_total else 0.0,
            "total_input_tokens": int(tok_in),
            "total_output_tokens": int(tok_out),
            "total_tokens": int(tok_in + tok_out),
        }

    def asgi_app(self):
        """ASGI app that serves the Prometheus text format."""
        return make_asgi_app(registry=self.registry)


# Application-wide metrics collector.
metrics = MetricsCollector()


# =========================================================
# 3. REQUEST TIMER (unchanged)
# =========================================================


class RequestTimer:
    """Context manager that measures elapsed time in milliseconds."""

    def __enter__(self):
        self.start = perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.elapsed_ms = (perf_counter() - self.start) * 1000
        return False