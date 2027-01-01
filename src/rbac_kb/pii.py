"""PII detection and masking for retrieved text.

Masks, in order (order matters so longer/structured IDs are consumed before
the generic phone pattern can partially match them):
  1. Card-like       4111 1111 1111 1111  (13-19 digits, Luhn-checked)
  2. PAN-like        ABCDE1234F
  3. Aadhaar-like    1234 5678 9012  (also unspaced / hyphenated 12 digits)
  4. Email           name@example.com
  5. Phone           +91 98765 43210 / 9876543210 / 022-4890-1234 style

Masking keeps a small tail (last 4 digits / domain) so results stay useful
for support workflows without exposing the full identifier.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# 13-19 digits, optionally space/hyphen grouped. Candidates are only
# masked when they pass the Luhn checksum, so plain order/reference
# numbers of a similar length are left alone.
_CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
# 12 digits, optionally grouped 4-4-4 with spaces or hyphens. First digit
# 2-9 follows the Aadhaar convention and avoids matching plain years etc.
# Negative lookbehind for "+" keeps +91<10-digit mobile> from being read as
# a 12-digit Aadhaar number.
_AADHAAR = re.compile(r"(?<![\d+])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Indian mobile (+91 optional, starts 6-9) and common landline shapes.
_PHONE = re.compile(
    r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"
    r"|(?<!\d)0\d{2,4}[\s-](?:\d{4}[\s-]\d{4}|\d{6,8})(?!\d)"
)


@dataclass
class MaskResult:
    text: str
    counts: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _mask_pan(m: re.Match) -> str:
    v = m.group(0)
    return "XXXXX" + v[5:9] + "X"


def _mask_aadhaar(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    return f"XXXX XXXX {digits[-4:]}"


def _mask_email(m: re.Match) -> str:
    local, _, domain = m.group(0).partition("@")
    return f"{local[:1]}***@{domain}"


def _mask_phone(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    return f"******{digits[-4:]}"


_PATTERNS = [
    ("pan", _PAN, _mask_pan),
    ("aadhaar", _AADHAAR, _mask_aadhaar),
    ("email", _EMAIL, _mask_email),
    ("phone", _PHONE, _mask_phone),
]


def mask_pii(text: str) -> MaskResult:
    """Return ``text`` with PII masked plus per-type match counts."""
    counts: dict[str, int] = {}
    out = text

    def _mask_card(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if not _luhn_ok(digits):
            return m.group(0)
        counts["card"] = counts.get("card", 0) + 1
        return f"XXXX XXXX XXXX {digits[-4:]}"

    out = _CARD.sub(_mask_card, out)
    for name, pattern, repl in _PATTERNS:
        out, n = pattern.subn(repl, out)
        if n:
            counts[name] = n
    return MaskResult(text=out, counts=counts)
