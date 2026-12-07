"""
Local-only switch and the single gate every outbound text must pass.

MEDSCRIBE_LOCAL_ONLY=1   no network calls at all: correction uses backend.local
                         (rule extractor + trigram retriever), Groq clients
                         refuse to start, SOAP generation is unavailable.
otherwise                text sent to Groq is redacted first (backend.privacy.redaction).
"""

from __future__ import annotations

import logging
import os

from backend.privacy.redaction import redact

log = logging.getLogger(__name__)


class OutboundBlocked(RuntimeError):
    """Raised when code tries to send data off the machine in local-only mode."""


def local_only() -> bool:
    return os.getenv("MEDSCRIBE_LOCAL_ONLY", "0").strip().lower() in ("1", "true", "yes", "on")


def ensure_network_allowed(service: str) -> None:
    if local_only():
        raise OutboundBlocked(f"{service}: network calls are disabled (MEDSCRIBE_LOCAL_ONLY=1)")


def prepare_outbound(text: str, service: str) -> str:
    """Redact `text` for sending to `service`. Logs only counts, never content."""
    ensure_network_allowed(service)
    r = redact(text)
    if r.total:
        log.info("Redacted %d identifier(s) before sending to %s: %s", r.total, service, dict(r.counts))
    return r.text
