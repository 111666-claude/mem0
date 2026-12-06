"""Log redaction for credentials.

The auth migration introduces key rotation and project-scoped keys; during a
rotation window a request can carry a key that is about to be superseded, and
debug logging or uvicorn's access log could otherwise serialize the raw
credential. Every log record emitted through the standard logging machinery is
scrubbed by :class:`RedactingFilter` before handlers format it.

The redaction is deliberately pattern-based and conservative: it masks the
Mem0 key schemes (``m0sk_`` / ``m0pk_``), Bearer tokens, and common
``header=value`` / ``key: value`` credential shapes. It never alters request
bodies or responses — only log text.
"""

from __future__ import annotations

import logging
import re
from re import Pattern

#: Mem0 API key schemes. The secret alphabet is urlsafe-base64 (includes
#: ``_`` and ``-``), so run to the first whitespace/quote/control character.
_MEM0_KEY_RE: Pattern[str] = re.compile(r"\bm0[sp]k_[A-Za-z0-9_-]{8,}")

#: Authorization: Bearer <token> (JWTs contain dots; allow the usual token chars).
_BEARER_RE: Pattern[str] = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+")

#: Credential assignments / header renderings, e.g.
#:   X-API-Key: m0sk_...   /   "api_key": "..."   /   api_key=...
#: The value class excludes whitespace, quotes, and common delimiters.
_CREDENTIAL_FIELD_RE: Pattern[str] = re.compile(
    r"(?i)((?:x-)?api[_\-]?key|authorization|password|passwd|secret|token|jwt|"
    r"admin[_\-]?api[_\-]?key|key_hash|key_fingerprint)"
    r"(\s*[:=]\s*)(?:\"|')?([^\s\"',;}\])]+)"
)

#: Long random-looking env-style secrets assigned to known secret names is
#: already covered above; this catches raw ``m0`` keys embedded in sentences.
_REDACTED = "[redacted]"


def redact_text(text: str) -> str:
    """Return ``text`` with every recognized credential pattern masked."""
    if not text:
        return text
    redacted = _MEM0_KEY_RE.sub(_REDACTED, text)
    redacted = _BEARER_RE.sub(lambda m: m.group(1) + _REDACTED, redacted)

    def _mask_field(match: re.Match[str]) -> str:
        name, sep, _value = match.group(1), match.group(2), match.group(3)
        # A fingerprint/hash is already irreversible; leave its value intact so
        # audit logs stay correlatable. Everything else is a live credential.
        if name.lower().replace("-", "_") in {"key_fingerprint", "key_hash"}:
            return match.group(0)
        return f"{name}{sep}{_REDACTED}"

    redacted = _CREDENTIAL_FIELD_RE.sub(_mask_field, redacted)
    return redacted


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs the rendered message and lazy args."""

    def filter(self, record: logging.LogRecord) -> bool:
        scrub_record(record)
        return True


def scrub_record(record: logging.LogRecord) -> None:
    """Redact a record's message, lazy args and exception args in place."""
    try:
        if record.args:
            # Force lazy formatting into record.msg so positional args
            # containing secrets are redacted too.
            record.msg = record.getMessage()
            record.args = ()
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        # Exception tracebacks are rendered by the handler from exc_info;
        # scrub the exception message in place as well.
        if record.exc_info and record.exc_info[1] is not None:
            exc = record.exc_info[1]
            if hasattr(exc, "args") and exc.args:
                exc.args = tuple(redact_text(str(arg)) for arg in exc.args)
    except Exception:  # pragma: no cover - redaction must never break logging
        pass


def install_log_redaction() -> None:
    """Install credential redaction across the whole logging pipeline.

    Three layers, so no log path can leak a raw key:

    1. a wrapped :func:`logging.getLogRecordFactory` scrubs every record at
       creation time (covers child loggers and handlers added later);
    2. a :class:`RedactingFilter` on the root and uvicorn loggers;
    3. the same filter on every handler attached to those loggers (covers
       ``exc_info`` rendering and propagated records).

    Idempotent: repeated calls do not stack factories or filters.
    """
    filter_instance = RedactingFilter()

    # 1) Record factory chokepoint.
    current_factory = logging.getLogRecordFactory()
    if not getattr(current_factory, "_mem0_redacting", False):

        def redacting_factory(*args, **kwargs):
            record = current_factory(*args, **kwargs)
            scrub_record(record)
            return record

        redacting_factory._mem0_redacting = True  # type: ignore[attr-defined]
        logging.setLogRecordFactory(redacting_factory)

    # 2) Logger-level filters (records logged directly to these loggers).
    loggers = [logging.getLogger()]
    for logger_name in ("uvicorn", "uvicorn.access", "uvicorn.error", "fastapi"):
        loggers.append(logging.getLogger(logger_name))

    for logger in loggers:
        if not any(isinstance(f, RedactingFilter) for f in logger.filters):
            logger.addFilter(filter_instance)
        # 3) Handler-level filters (propagated records / formatted output).
        for handler in list(logger.handlers):
            if not any(isinstance(f, RedactingFilter) for f in handler.filters):
                handler.addFilter(filter_instance)
