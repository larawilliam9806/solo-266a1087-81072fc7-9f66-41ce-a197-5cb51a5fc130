"""Deployment-level configuration via environment variables.

Two knobs control how the speculative-decoding endpoint deals with a slow
or overloaded draft model:

* ``DRAFT_TIMEOUT_MS``        -- default per-round wait limit for the draft
  model.  A request may override it with its own ``draft_timeout_ms``.
* ``MAX_CONCURRENT_DRAFTS``   -- number of draft calls that may run
  concurrently **in this process**.  Rounds that cannot get a slot skip
  drafting and let the target model emit one greedy token instead.

Both are parsed defensively: missing/invalid values fall back to the
defaults, out-of-range values are clamped (with a warning either way).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

log = logging.getLogger(__name__)

ENV_DRAFT_TIMEOUT_MS = "DRAFT_TIMEOUT_MS"
ENV_MAX_CONCURRENT_DRAFTS = "MAX_CONCURRENT_DRAFTS"

DEFAULT_DRAFT_TIMEOUT_MS = 1000.0
DEFAULT_MAX_CONCURRENT_DRAFTS = 4

MIN_TIMEOUT_MS = 1.0
MAX_TIMEOUT_MS = 600_000.0
MIN_CONCURRENT_DRAFTS = 1
MAX_CONCURRENT_DRAFTS = 1024


@dataclass(frozen=True)
class ServiceSettings:
    """Effective service-level draft controls."""

    draft_timeout_ms: float       # default per-round draft wait limit
    max_concurrent_drafts: int    # process-wide draft call slots


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        log.warning("%s=%r is not a number; using default %s", name, raw, default)
        return default
    if not lo <= value <= hi:
        clamped = min(max(value, lo), hi)
        log.warning("%s=%r out of range [%s, %s]; clamped to %s",
                    name, raw, lo, hi, clamped)
        return clamped
    return value


def load_settings() -> ServiceSettings:
    return ServiceSettings(
        draft_timeout_ms=_env_float(
            ENV_DRAFT_TIMEOUT_MS,
            DEFAULT_DRAFT_TIMEOUT_MS,
            MIN_TIMEOUT_MS,
            MAX_TIMEOUT_MS,
        ),
        max_concurrent_drafts=int(_env_float(
            ENV_MAX_CONCURRENT_DRAFTS,
            DEFAULT_MAX_CONCURRENT_DRAFTS,
            MIN_CONCURRENT_DRAFTS,
            MAX_CONCURRENT_DRAFTS,
        )),
    )
