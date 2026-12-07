"""
Rule-based redaction of common direct identifiers, applied before any text
leaves the process (and as a last-resort filter on log records).

Covered patterns: email, URL, IP address, phone/fax, SSN, MRN and other
labelled record/account numbers, full dates and month-day dates, street
addresses, state+ZIP, ages over 89, and names that follow an honorific
(Mr/Mrs/Ms/Dr ...) or an explicit label ("Name:", "Patient name:", "my name is").

This is pattern matching, not de-identification. It will miss names that
appear without a cue word, nicknames, rare formats and any identifier
written in words. Read docs/SAFETY.md before relying on it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
          r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_NAME = r"[A-Z][a-z'’-]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z'’-]+){0,2}"

# Order matters: more specific patterns first.
PATTERNS: list[tuple[str, re.Pattern, str]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "[EMAIL]"),
    ("URL", re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I), "[URL]"),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    ("MRN", re.compile(r"\b(?:MRN|medical\s+record\s+(?:number|no\.?|#))\s*[:#]?\s*[A-Z0-9][A-Z0-9-]{3,}\b", re.I), "[MRN]"),
    ("ID", re.compile(r"\b(?:account|acct|policy|member|insurance|subscriber|license|licence)\s*(?:number|no\.?|#|id)\s*[:#]?\s*[A-Z0-9][A-Z0-9-]{3,}\b", re.I), "[ID]"),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[PHONE]"),
    ("DATE", re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})\b"), "[DATE]"),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "[DATE]"),
    ("DATE", re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"), "[DATE]"),
    ("DATE", re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH},?\s+\d{{4}}\b"), "[DATE]"),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Court|Ct|Way|Place|Pl|Terrace)\b\.?"), "[ADDRESS]"),
    ("ZIP", re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b"), "[ZIP]"),
    ("AGE", re.compile(r"\b(?:9\d|1[0-2]\d)[\s-](?:years?|yrs?)[\s-]old\b", re.I), "[AGE>89]"),
    ("NAME", re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof)\.?\s+{_NAME}"), "[NAME]"),
    # Explicit labels only. A bare "Patient:" speaker label is NOT a cue: in
    # "Patient: Sulfa, I think" the next word is a drug, not a name.
    ("NAME", re.compile(rf"(?i:\b(?:patient(?:'s)?\s+name\s*:|name\s*:|my\s+name\s+is))\s*{_NAME}"), "[NAME]"),
]

# Capitalised words that can follow a cue but are not names.
_NOT_NAMES = {"Doctor", "Patient", "Assessment", "Plan", "Okay", "Yes", "No", "The", "Here", "Same"}


@dataclass
class Redaction:
    text: str
    counts: Counter = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def redact(text: str) -> Redaction:
    counts: Counter = Counter()
    out = text
    for kind, pat, repl in PATTERNS:
        def sub(m: re.Match, kind=kind, repl=repl) -> str:
            span = m.group(0)
            if kind == "NAME":
                tail = span.split()[-1].strip(".,")
                if tail in _NOT_NAMES:
                    return span
                head = re.match(r"(?i)(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof)\.?\s+|(?:patient(?:'s)?\s+name\s*:|name\s*:|my\s+name\s+is)\s*", span)
                counts[kind] += 1
                return (head.group(0) if head else "") + repl
            counts[kind] += 1
            return repl
        out = pat.sub(sub, out)
    return Redaction(out, counts)
