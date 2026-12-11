"""Formato numérico y metadatos visuales de estado."""

from __future__ import annotations

from core.specs import STATUS_OK, STATUS_OUT, STATUS_WARN

STATUS_META = {
    STATUS_OK: {
        "label": "ÓPTIMO",
        "short": "OK",
        "icon": "✓",
        "color": "#15803d",
        "bg": "#ecfdf5",
        "border": "#86efac",
    },
    STATUS_WARN: {
        "label": "EN LÍMITE",
        "short": "LÍMITE",
        "icon": "!",
        "color": "#b45309",
        "bg": "#fffbeb",
        "border": "#fcd34d",
    },
    STATUS_OUT: {
        "label": "FUERA",
        "short": "FUERA",
        "icon": "✕",
        "color": "#b91c1c",
        "bg": "#fef2f2",
        "border": "#fca5a5",
    },
}

VERDICT_META = {
    "APROBADO": {
        "icon": "✅",
        "color": "#065f46",
        "bg": "#ecfdf5",
        "border": "#6ee7b7",
        "accent": "#059669",
        "headline": "LOTE APROBADO",
    },
    "EN LÍMITE": {
        "icon": "⚠️",
        "color": "#92400e",
        "bg": "#fffbeb",
        "border": "#fcd34d",
        "accent": "#d97706",
        "headline": "LOTE EN LÍMITE",
    },
    "RECHAZADO": {
        "icon": "⛔",
        "color": "#991b1b",
        "bg": "#fef2f2",
        "border": "#fca5a5",
        "accent": "#dc2626",
        "headline": "LOTE RECHAZADO",
    },
}


def fmt(value: float | None, decimals: int = 2, unit: str = "", comma: bool = True) -> str:
    if value is None:
        return "—"
    text = f"{float(value):.{decimals}f}"
    if comma:
        text = text.replace(".", ",")
    return f"{text} {unit}".strip()


def fmt_signed(value: float, decimals: int = 2) -> str:
    text = f"{float(value):+.{decimals}f}".replace(".", ",")
    return text


def status_meta(status: str) -> dict:
    return STATUS_META.get(status, STATUS_META[STATUS_OUT])


def status_text(status: str) -> str:
    return status_meta(status)["label"]


def verdict_meta(verdict: str) -> dict:
    return VERDICT_META.get(verdict, VERDICT_META["RECHAZADO"])
