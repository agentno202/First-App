"""
monitoring/monitor.py

Structured monitoring for the inference pipeline.

Tracks per-request:
  - End-to-end latency
  - Latency of each step (embed, retrieve, generate)
  - Retrieval quality (top similarity score)
  - Cache hit/miss at each layer
  - Token usage and estimated cost
  - Errors with full context

In production swap the in-memory store for Application Insights,
Datadog, or Prometheus. The interface stays the same.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# In-memory store — replace with time-series DB in production
_request_log: list = []

# GPT-4o-mini pricing as of 2025
_COST_PER_INPUT_TOKEN  = 0.15  / 1_000_000
_COST_PER_OUTPUT_TOKEN = 0.60  / 1_000_000


@dataclass
class RequestMetrics:
    """Metrics captured for one inference request."""
    request_id:      str
    trade:           str
    sector:          str
    endpoint:        str

    # Step timings (seconds)
    embed_time:      float = 0.0
    retrieve_time:   float = 0.0
    generate_time:   float = 0.0
    total_time:      float = 0.0

    # Quality
    top_similarity:  float = 0.0
    chunks_used:     int   = 0

    # Cache
    embed_cache_hit:    bool = False
    retrieve_cache_hit: bool = False
    llm_cache_hit:      bool = False

    # Cost
    prompt_tokens:     int   = 0
    completion_tokens: int   = 0
    estimated_cost:    float = 0.0

    # Outcome
    success:  bool = True
    error:    str  = ""


class RequestTimer:
    """
    Context manager that times a code block.

    Usage:
        with RequestTimer() as t:
            result = await some_operation()
        elapsed = t.elapsed  # seconds
    """
    def __init__(self):
        self.elapsed = 0.0
        self._start  = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start


def record(metrics: RequestMetrics) -> None:
    """
    Save metrics and write a structured log line.

    Log format is consistent — easy to parse with grep or a log aggregator.
    In production send to Application Insights or Datadog here.
    """
    # Estimate cost
    metrics.estimated_cost = (
        metrics.prompt_tokens     * _COST_PER_INPUT_TOKEN +
        metrics.completion_tokens * _COST_PER_OUTPUT_TOKEN
    )

    _request_log.append(metrics)

    cache_flags = (
        f"emb={'HIT' if metrics.embed_cache_hit else 'miss'} "
        f"ret={'HIT' if metrics.retrieve_cache_hit else 'miss'} "
        f"llm={'HIT' if metrics.llm_cache_hit else 'miss'}"
    )

    if metrics.success:
        logger.info(
            "REQUEST OK  | %s | trade=%-12s sector=%-12s | "
            "total=%.2fs (emb=%.2f ret=%.2f gen=%.2f) | "
            "sim=%.3f chunks=%d | cache: %s | tokens=%d cost=$%.5f",
            metrics.endpoint,
            metrics.trade, metrics.sector,
            metrics.total_time,
            metrics.embed_time, metrics.retrieve_time, metrics.generate_time,
            metrics.top_similarity, metrics.chunks_used,
            cache_flags,
            metrics.prompt_tokens + metrics.completion_tokens,
            metrics.estimated_cost,
        )
    else:
        logger.error(
            "REQUEST ERR | %s | trade=%s sector=%s | total=%.2fs | error=%s",
            metrics.endpoint, metrics.trade, metrics.sector,
            metrics.total_time, metrics.error,
        )

    # Alert on slow requests
    if metrics.total_time > 15.0:
        logger.warning(
            "SLOW REQUEST: %.1fs for %s — consider checking cache or reducing chunk count",
            metrics.total_time, metrics.endpoint,
        )

    # Alert on poor retrieval
    if metrics.top_similarity < 0.5 and not metrics.retrieve_cache_hit:
        logger.warning(
            "LOW RETRIEVAL SCORE: %.3f for trade=%s sector=%s "
            "— no good match in the index, consider ingesting more documents",
            metrics.top_similarity, metrics.trade, metrics.sector,
        )


def get_summary() -> dict:
    """Return aggregate stats across all requests since startup."""
    if not _request_log:
        return {"total_requests": 0}

    success = [r for r in _request_log if r.success]
    failed  = [r for r in _request_log if not r.success]

    def avg(values):
        return round(sum(values) / len(values), 3) if values else 0.0

    cache_hits = sum(
        1 for r in success
        if r.embed_cache_hit and r.retrieve_cache_hit and r.llm_cache_hit
    )

    return {
        "total_requests":     len(_request_log),
        "success":            len(success),
        "failed":             len(failed),
        "avg_latency_s":      avg([r.total_time      for r in success]),
        "avg_similarity":     avg([r.top_similarity  for r in success]),
        "full_cache_hit_rate": round(cache_hits / len(success), 3) if success else 0,
        "total_tokens":       sum(r.prompt_tokens + r.completion_tokens for r in success),
        "total_cost_usd":     round(sum(r.estimated_cost for r in success), 5),
    }
