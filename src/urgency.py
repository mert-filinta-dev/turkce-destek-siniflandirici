"""Rule-based urgency scoring for support messages (high / medium / low)."""
from __future__ import annotations

from .classifier import turkish_lower

HIGH = ("hacklendi", "çalındı", "izinsiz", "dolandır", "yetkisiz", "acil", "kayboldu", "gitti", "erişemiyorum")
MEDIUM = ("bekliyor", "gelmedi", "hala", "hâlâ", "saattir", "gündür", "reddedildi", "donduruldu", "kilitlendi")

# Categories that involve money or account access start one level higher.
SENSITIVE_CATEGORIES = {"para_cekme", "guvenlik"}


def urgency(text: str, category: str | None = None) -> str:
    t = turkish_lower(text)
    if any(word in t for word in HIGH):
        return "high"
    level = "medium" if any(word in t for word in MEDIUM) else "low"
    if category in SENSITIVE_CATEGORIES and level == "low":
        level = "medium"
    elif category in SENSITIVE_CATEGORIES and level == "medium":
        level = "high"
    return level
