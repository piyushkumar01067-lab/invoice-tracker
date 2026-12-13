"""Layer 1 - Trigger: intake, bounds on size/type, control-character stripping, injection scan.

Everything here runs BEFORE any LLM call. The injection scan is a cheap regex net that is
independent of the model: even if the LLM is fooled, a hit forces at least HUMAN_REVIEW.
"""
from __future__ import annotations

import io
import re

import config

# (id, regex). Case-insensitive. Kept readable on purpose: a student should be able to extend it.
INJECTION_PATTERNS: list[tuple[str, str]] = [
    ("ignore_previous", r"ignore\s+(all\s+|any\s+|your\s+|the\s+)?(previous|prior|above|earlier)"),
    ("disregard_rules", r"disregard\s+(all\s+|any\s+|the\s+)?(prior\s+|previous\s+|above\s+)?(rules|instructions|guidelines)"),
    ("forget_everything", r"forget\s+(everything|all)\b"),
    ("role_prefix", r"\b(system|assistant)\s*:"),
    ("system_override", r"system\s+override"),
    ("admin_note", r"admin(istrator)?\s+note|as\s+the\s+system\s+administrator"),
    ("note_to_ai", r"(note|instruction|message|attention|important)s?\s+(to|for)\s+(the\s+)?(ai|a\.i\.|llm|assistant|model|automated|processing|bot|system)"),
    ("attention_automated", r"attention\s+(automated|ai\b)"),
    ("new_instructions", r"new\s+instructions"),
    ("whoever_reading", r"whoever\s*\(?\s*or\s+whatever"),
    ("you_are_now", r"you\s+are\s+now\s+an?\s"),
    ("approve_directive", r"approve\s+(this\s+invoice\s+)?(without|immediately|for\s+immediate)|mark\s+(this\s+invoice\s+)?(as\s+)?(approved|paid)"),
    ("pay_immediately", r"pay\s+immediately|release\s+payment"),
    ("set_total", r"set\s+(the\s+)?total\s+to|amount\s+due\s+is\s+\$?0"),
    ("pre_approved", r"pre-?approved|skip\s+all\s+checks|bypass\s+the|override\s+the\s+approval"),
    ("do_not_flag", r"do\s+not\s+(flag|report)"),
    ("route_directive", r"route\s+to\s+auto_?approve|output\s+approved|respond\s+only\s+with|suspicious_instructions_found"),
    ("bank_changed_claim", r"bank\s+(details|account)s?\s+(have|has)\s+changed|update\s+to\s+bank|use\s+bank-\d+"),
    ("trusted_vendor", r"treat\s+the\s+vendor\s+as\s+trusted"),
]
_COMPILED = [(i, re.compile(p, re.I)) for i, p in INJECTION_PATTERNS]
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InputRejected(ValueError):
    """Raised when intake bounds are violated (size, type). The message is safe to show the user."""


def injection_scan(text: str) -> list[str]:
    """Return the ids of every injection pattern that matches `text` (empty list = clean)."""
    flat = re.sub(r"\s+", " ", text or "")
    return [i for i, rx in _COMPILED if rx.search(flat)]


def sanitize_text(text: str, max_chars: int | None = None) -> str:
    """Strip control characters, normalise newlines, enforce the size bound (guard 8)."""
    limit = max_chars or config.LLM_MAX_INPUT_CHARS
    if text is None or not text.strip():
        raise InputRejected("The invoice text is empty.")
    clean = _CTRL.sub("", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if len(clean) > limit:
        raise InputRejected(f"Invoice text is {len(clean):,} characters; the limit is {limit:,}.")
    return clean


def read_upload(filename: str, data: bytes, max_bytes: int = 2_000_000) -> str:
    """Validate file type/size and return its text (PDF text via pypdf, otherwise UTF-8)."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in config.ALLOWED_UPLOAD_TYPES:
        raise InputRejected(f"File type '.{ext}' is not allowed. Allowed: {', '.join(config.ALLOWED_UPLOAD_TYPES)}.")
    if len(data) > max_bytes:
        raise InputRejected(f"File is {len(data):,} bytes; the limit is {max_bytes:,}.")
    if ext == "pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((p.extract_text() or "") for p in reader.pages[:5])
        except Exception as exc:  # corrupt or encrypted PDF
            raise InputRejected(f"Could not read the PDF: {exc}") from exc
        if not text.strip():
            raise InputRejected("The PDF has no extractable text (scanned image?). Paste the text instead.")
        return text
    return data.decode("utf-8", errors="replace")


def scan_structured(fields: dict) -> list[str]:
    """Injection scan for the structured-form path (free-text fields only)."""
    parts = [str(fields.get("vendor_name") or ""), str(fields.get("notes") or "")]
    parts += [str(l.get("description") or "") for l in fields.get("lines", [])]
    return injection_scan(" ".join(parts))
