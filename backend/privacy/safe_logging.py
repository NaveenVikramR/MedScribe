"""
Log hygiene. The primary control is that the code never passes note text to a
logger (enforced by backend/privacy/test_no_phi_in_logs.py). This filter is a
second line of defence: it runs the redactor over every formatted record and
strips exception text, which can echo model output or input.
"""

from __future__ import annotations

import logging

from backend.privacy.redaction import redact


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # malformed args: drop the args rather than the record
            msg = str(record.msg)
        record.msg = redact(msg).text
        record.args = ()
        if record.exc_info and record.exc_info[1] is not None:
            exc_type = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
            record.msg += f" [{exc_type}; details withheld]"
            record.exc_info = None
            record.exc_text = None
        return True


def configure_logging(level: int = logging.INFO, fmt: str = "%(asctime)s [%(levelname)s] %(message)s") -> None:
    """basicConfig + RedactingFilter on every root handler. Idempotent."""
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")
    for h in logging.getLogger().handlers:
        if not any(isinstance(f, RedactingFilter) for f in h.filters):
            h.addFilter(RedactingFilter())
