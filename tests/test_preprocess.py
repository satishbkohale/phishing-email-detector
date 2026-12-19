"""Unit tests for shared text preprocessing in ml.preprocess."""

from __future__ import annotations

from ml.preprocess import EMAIL_TOKEN, NUM_TOKEN, URL_TOKEN, clean_text


def test_replaces_urls_with_urltoken() -> None:
    text = "Visit https://evil.example/login or http://a.b or www.test.com now."
    cleaned = clean_text(text)
    assert cleaned.count(URL_TOKEN) == 3
    assert "http" not in cleaned
    assert "www" not in cleaned


def test_replaces_emails_with_emailtoken() -> None:
    text = "Contact support@evil-example.com or Admin <admin@example.org>."
    cleaned = clean_text(text)
    assert cleaned.count(EMAIL_TOKEN) == 2
    assert "@" not in cleaned
    assert "support" not in cleaned


def test_replaces_numbers_with_numtoken() -> None:
    text = "Invoice #4821 for $1,250.99 due on 2026-12-31."
    cleaned = clean_text(text)
    assert cleaned.count(NUM_TOKEN) == 3
    assert not any(ch.isdigit() for ch in cleaned)


def test_strips_html_and_preserves_link_targets() -> None:
    html = (
        "<html><head><style>body { color: red; }</style></head>"
        "<body><script>alert(1)</script>"
        "<p>Urgent: <a href=\"https://phish.example/reset\">Verify</a> "
        "or <a href=\"mailto:help@phish.example\">email us</a> &amp; act fast!</p>"
        "</body></html>"
    )
    cleaned = clean_text(html)
    assert "alert" not in cleaned
    assert "color" not in cleaned
    assert "<html>" not in cleaned
    assert URL_TOKEN in cleaned
    assert EMAIL_TOKEN in cleaned
    assert "urgent" in cleaned
    assert "verify" in cleaned
    assert "act fast" in cleaned


def test_url_with_userinfo_stays_urltoken() -> None:
    text = "Click https://user@evil.example/auth immediately."
    cleaned = clean_text(text)
    assert URL_TOKEN in cleaned
    assert EMAIL_TOKEN not in cleaned


def test_normalizes_case_punctuation_and_whitespace() -> None:
    text = "  HELLO,   WORLD!!!   Re-Verify...   "
    assert clean_text(text) == "hello world re verify"


def test_handles_empty_and_none_inputs() -> None:
    assert clean_text("") == ""
    assert clean_text("   \n\t  ") == ""
    assert clean_text(None) == ""
