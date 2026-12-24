"""Lightweight, dependency-free checks for social-media-style translations.

These are diagnostics, not ground truth. For example, a number may legitimately
be written out as a word ("4" -> "four"), so a missed number is a prompt for
review rather than proof of a bad translation.
"""

from __future__ import annotations

import re
import unicodedata

# Unicode name fragments for common scripts. Extend as new target languages
# are added to the config.
SCRIPT_MARKERS: dict[str, tuple[str, ...]] = {
    "Latn": ("LATIN",),
    "Arab": ("ARABIC",),
    "Cyrl": ("CYRILLIC",),
    "Deva": ("DEVANAGARI",),
    "Hani": ("CJK UNIFIED", "IDEOGRAPH"),
    "Hang": ("HANGUL",),
    "Jpan": ("HIRAGANA", "KATAKANA", "CJK UNIFIED"),
    "Grek": ("GREEK",),
    "Hebr": ("HEBREW",),
    "Ethi": ("ETHIOPIC",),
    "Beng": ("BENGALI",),
    "Taml": ("TAMIL",),
    "Telu": ("TELUGU",),
    "Thai": ("THAI",),
    "Geor": ("GEORGIAN",),
    "Armn": ("ARMENIAN",),
    "Khmr": ("KHMER",),
    "Laoo": ("LAO",),
    "Mymr": ("MYANMAR",),
    "Sinh": ("SINHALA",),
    "Gujr": ("GUJARATI",),
    "Guru": ("GURMUKHI",),
    "Knda": ("KANNADA",),
    "Mlym": ("MALAYALAM",),
    "Orya": ("ORIYA",),
    "Tibt": ("TIBETAN",),
}

_DIGIT_TRANSLATION = str.maketrans(
    {
        **{chr(0x0660 + i): str(i) for i in range(10)},  # Arabic-Indic
        **{chr(0x06F0 + i): str(i) for i in range(10)},  # Extended Arabic-Indic
        **{chr(0x0966 + i): str(i) for i in range(10)},  # Devanagari
    }
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<![\w@])@[\w.]+", re.UNICODE)
_HASHTAG_RE = re.compile(r"(?<!\w)#\w+", re.UNICODE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_EMOJI_RE = re.compile(
    "["
    "\U0001f000-\U0001faff"
    "\U00002600-\U000027bf"
    "\U00002b00-\U00002bff"
    "]"
)
_URL_TRAILING = ".,;:!?)]}>\"'"


def normalize_digits(text: str) -> str:
    return text.translate(_DIGIT_TRANSLATION)


def _strip_trailing(text: str) -> str:
    return text.rstrip(_URL_TRAILING)


def script_ok(text: str, expected_script: str | None) -> bool | None:
    """Return whether the letters in text are mostly in expected_script.

    Returns True when there are no letters (e.g. emoji-only) or the script is
    unknown, so that the check never penalizes text it cannot judge.
    """
    if not expected_script:
        return None
    markers = SCRIPT_MARKERS.get(expected_script)
    if not markers:
        return None
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return True
    expected = 0
    for ch in letters:
        name = unicodedata.name(ch, "")
        if any(marker in name for marker in markers):
            expected += 1
    return (expected / len(letters)) >= 0.5


def normalize_for_identical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    chars = []
    for ch in text:
        category = unicodedata.category(ch)
        if category.startswith(("P", "Z", "C")):
            continue
        chars.append(ch)
    return "".join(chars)


def identical_to_source(source: str, hypothesis: str) -> bool:
    source_norm = normalize_for_identical(source)
    return bool(source_norm) and source_norm == normalize_for_identical(hypothesis)


def extract_numbers(text: str) -> list[str]:
    return _NUMBER_RE.findall(normalize_digits(text))


def extract_emojis(text: str) -> list[str]:
    # Keep unique base emojis; variation selectors / ZWJ are ignored.
    seen: list[str] = []
    for match in _EMOJI_RE.findall(text):
        if match not in seen:
            seen.append(match)
    return seen


def _contains_token(haystack: str, token: str) -> bool:
    pattern = r"(?<!\d)" + re.escape(token) + r"(?!\d)"
    return re.search(pattern, haystack) is not None


def _preservation_rate(source_items: list[str], hypothesis_lower: str, *, numeric: bool = False) -> float | None:
    if not source_items:
        return None
    if numeric:
        hyp = normalize_digits(hypothesis_lower)
        hits = sum(1 for item in source_items if _contains_token(hyp, item))
    else:
        hits = sum(1 for item in source_items if item.lower() in hypothesis_lower)
    return hits / len(source_items)


def preservation_rates(source: str, hypothesis: str) -> dict[str, float | None]:
    """Fraction of source entities preserved in the hypothesis, by entity type.

    Returns None for an entity type when the source contains none of it.
    """
    hyp_lower = hypothesis.casefold()
    source_norm = normalize_digits(source)

    emails = [_strip_trailing(e) for e in _EMAIL_RE.findall(source)]
    without_emails = _EMAIL_RE.sub(" ", source)
    urls = [_strip_trailing(u) for u in _URL_RE.findall(without_emails)]
    without_urls = _URL_RE.sub(" ", without_emails)
    mentions = [m.rstrip(".") for m in _MENTION_RE.findall(without_urls)]
    hashtags = _HASHTAG_RE.findall(without_urls)
    numbers = extract_numbers(source)
    emojis = extract_emojis(source)

    return {
        "numbers": _preservation_rate(numbers, hyp_lower, numeric=True),
        "urls": _preservation_rate(urls, hyp_lower),
        "emails": _preservation_rate(emails, hyp_lower),
        "mentions": _preservation_rate(mentions, hyp_lower),
        "hashtags": _preservation_rate(hashtags, hyp_lower),
        "emojis": _preservation_rate(emojis, hyp_lower),
    }


def length_ratio(hypothesis: str, reference: str) -> float | None:
    if not reference:
        return None
    return len(hypothesis) / max(1, len(reference))
