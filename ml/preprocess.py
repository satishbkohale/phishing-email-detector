"""Shared text preprocessing utilities for PhishGuard.

This module exposes ``clean_text``, which is imported by both the training
pipeline (``ml/train.py``) and the FastAPI inference service (``backend/main.py``)
so that training-time and serving-time preprocessing are always identical.
"""

from __future__ import annotations

import logging
import re
import warnings
from typing import Optional

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

logger = logging.getLogger(__name__)

# Canonical placeholder tokens preserved as strong phishing signals.
URL_TOKEN: str = "urltoken"
EMAIL_TOKEN: str = "emailtoken"
NUM_TOKEN: str = "numtoken"

# Pre-compiled patterns for fast batch preprocessing.
_ANGLE_EMAIL_RE = re.compile(
    r"<([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})>"
)
_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"')\]}]+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"
)
_NUMBER_RE = re.compile(r"\d+(?:[.,:/\-]\d+)*")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")

_NOISE_TAGS = ("script", "style", "noscript")


def _strip_html(raw_text: str) -> str:
    """Strip HTML markup while keeping readable text and link targets.

    Args:
        raw_text: Input string that may contain HTML markup or entities.

    Returns:
        Plain text with HTML tags removed and ``script``/``style`` content
        discarded. Actionable link targets (``http(s)://``, ``www.``, ``mailto:``)
        are preserved inline when not already visible in the anchor text.
    """
    if "<" not in raw_text and "&" not in raw_text:
        return raw_text

    # Prevent BeautifulSoup from discarding angle-bracketed emails such as
    # "Support <support@example.com>" as unknown HTML tags.
    safe_text = _ANGLE_EMAIL_RE.sub(r" \1 ", raw_text)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
        soup = BeautifulSoup(safe_text, "html.parser")

    for tag in soup(_NOISE_TAGS):
        tag.decompose()

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        href_lower = href.lower()
        visible_lower = anchor.get_text(" ", strip=True).lower()

        if href_lower.startswith("mailto:"):
            target = href[len("mailto:"):].split("?", maxsplit=1)[0].strip()
            if target and target.lower() not in visible_lower:
                anchor.append(f" {target} ")
        elif href_lower.startswith(("http://", "https://", "www.")):
            if href_lower not in visible_lower:
                anchor.append(f" {href} ")

    return soup.get_text(separator=" ")


def clean_text(text: Optional[str]) -> str:
    """Normalize an email string for TF-IDF vectorization.

    Processing order:
        1. Return an empty string for ``None`` or non-string inputs.
        2. Strip HTML tags (preserving meaningful ``href`` link targets).
        3. Lowercase the text.
        4. Replace URLs with ``urltoken``, email addresses with ``emailtoken``,
           and numbers (including formatted amounts, dates, and phone fragments)
           with ``numtoken``.
        5. Remove punctuation and non-ASCII characters.
        6. Collapse repeated whitespace and strip leading/trailing spaces.

    Args:
        text: Raw email text (subject, body, or combined subject + body).

    Returns:
        Normalized plain-text string containing only lowercase ASCII letters,
        single spaces, and preserved signal tokens.
    """
    if text is None or not isinstance(text, str):
        return ""

    if not text.strip():
        return ""

    plain = _strip_html(text)
    lowered = plain.lower()

    # Replace URLs before emails so user@host inside URLs stays a urltoken.
    normalized = _URL_RE.sub(f" {URL_TOKEN} ", lowered)
    normalized = _EMAIL_RE.sub(f" {EMAIL_TOKEN} ", normalized)
    normalized = _NUMBER_RE.sub(f" {NUM_TOKEN} ", normalized)

    # All placeholder tokens are purely lowercase ASCII letters, so removing
    # everything outside [a-z\s] strips punctuation without harming tokens.
    normalized = _NON_ALPHA_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    return normalized
