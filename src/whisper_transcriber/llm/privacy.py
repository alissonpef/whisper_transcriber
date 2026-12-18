"""Secret detector (RF-19, R10).

Before any data is sent to the cloud, both the question and clipboard pass through here. A match
blocks cloud usage **even** with ``privacy.cloud_clipboard = "always"``: the answer falls back
to the local LLM. The detector returns only the secret *type*, never the matched text, so that
nothing sensitive reaches the logs.
"""

from __future__ import annotations

import re

# R10 patterns use minimum lengths to avoid matching ordinary text and partial prefixes.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("pem_block", re.compile(r"-----BEGIN [A-Z0-9 ]+-----")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    (
        "password_assignment",
        re.compile(
            r"(?i)(?<![a-z0-9])(?:password|passwd|pwd|senha|secret|api[_-]?key|access[_-]?token)"
            r"[\"']?\s*[:=]\s*[\"']?[^\s\"']{4,}"
        ),
    ),
)


def find_secrets(text: str | None) -> list[str]:
    """Secret types found in ``text`` (deduplicated, in table order)."""
    if not text:
        return []
    return [kind for kind, pattern in SECRET_PATTERNS if pattern.search(text)]


def has_secret(*texts: str | None) -> bool:
    return any(find_secrets(text) for text in texts)
