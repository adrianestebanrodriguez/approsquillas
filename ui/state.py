"""Estado de sesión: formulación activa, historial y navegación."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

import numpy as np
import pandas as pd
import streamlit as st

from core.specs import SpecSet, VariableSpec

FORM_KEY = "orp_formulation"
HISTORY_KEY = "orp_history"
NONCE_KEY = "orp_nonce"
PAGES_KEY = "_orp_pages"
FLASH_KEY = "_orp_flash"
OPT_KEY = "orp_optimization"
BATCH_KEY = "orp_batch"

WIDGET_PREFIX = "sim"


@dataclass(frozen=True)
class SavedLot:
    lote_id: str
    saved_at: str
    verdict: str
    values: dict[str, float]
    outputs: dict[str, float]
    statuses: dict[str, str]


def widget_key(key: str) -> str:
    return f"{WIDGET_PREFIX}::{key}"


def _clamp(value: float, spec: VariableSpec) -> float:
    low = spec.domain_min if spec.domain_min is not None else value
    high = spec.domain_max if spec.domain_max is not None else value
    return float(min(max(float(value), low), high))


def _snap(value: float, spec: VariableSpec) -> float:
    step = spec.step
    if not step or step <= 0 or not math.isfinite(step):
        return float(value)
    snapped = round(round(value / step) * step, 6)
    return float(snapped)


def ensure_state(specs: SpecSet) -> dict[str, float]:
    """Inicializa y sincroniza el estado antes de crear los widgets."""
    if FORM_KEY not in st.session_state:
        st.session_state[FORM_KEY] = specs.target_vector()
    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []
    if NONCE_KEY not in st.session_state:
        st.session_state[NONCE_KEY] = 0

    form: dict[str, Any] = dict(st.session_state[FORM_KEY])
    for spec in specs.inputs:
        key = widget_key(spec.key)
        current = st.session_state.get(key, form.get(spec.key, spec.target))
        value = _snap(_clamp(current, spec), spec)
        st.session_state[key] = value
        form[spec.key] = value
    st.session_state[FORM_KEY] = form
    return formulation(specs)


def formulation(specs: SpecSet) -> dict[str, float]:
    form = st.session_state.get(FORM_KEY, specs.target_vector())
    return {
        spec.key: float(form.get(spec.key, spec.target)) for spec in specs.inputs
    }


def capture_widgets(specs: SpecSet) -> dict[str, float]:
    """Lee los sliders y los guarda como formulación activa."""
    values: dict[str, float] = {}
    for spec in specs.inputs:
        raw = st.session_state.get(widget_key(spec.key), spec.target)
        values[spec.key] = _clamp(raw, spec)
    st.session_state[FORM_KEY] = values
    return values


def apply_formulation(specs: SpecSet, values: Mapping[str, Any]) -> dict[str, float]:
    """Fija formulación y sliders. Llamar solo antes de instanciar widgets."""
    form: dict[str, float] = {}
    for spec in specs.inputs:
        raw = float(values.get(spec.key, spec.target))
        value = _snap(_clamp(raw, spec), spec)
        form[spec.key] = value
        st.session_state[widget_key(spec.key)] = value
    st.session_state[FORM_KEY] = form
    return form


def random_formulation(specs: SpecSet, seed: int | None = None) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    lows, highs = specs.domain_bounds()
    return {
        spec.key: float(rng.uniform(lows[spec.key], highs[spec.key]))
        for spec in specs.inputs
    }


def save_lot(
    specs: SpecSet,
    values: Mapping[str, float],
    result,
    lote_id: str | None = None,
) -> SavedLot:
    history: list[SavedLot] = list(st.session_state.get(HISTORY_KEY, []))
    number = len(history) + 1
    lot = SavedLot(
        lote_id=(lote_id or "").strip() or f"L-{datetime.now():%Y%m%d}-{number:03d}",
        saved_at=datetime.now().strftime("%H:%M:%S"),
        verdict=result.verdict,
        values={key: float(values[key]) for key in specs.input_keys},
        outputs={output.key: float(output.value) for output in result.outputs},
        statuses={output.key: output.status for output in result.outputs},
    )
    history.insert(0, lot)
    st.session_state[HISTORY_KEY] = history[:50]
    return lot


def history() -> list[SavedLot]:
    return list(st.session_state.get(HISTORY_KEY, []))


def last_lot() -> SavedLot | None:
    items = history()
    return items[0] if items else None


def history_frame(specs: SpecSet) -> pd.DataFrame:
    items = history()
    if not items:
        return pd.DataFrame()
    rows = []
    for lot in items:
        row: dict[str, Any] = {
            "lote": lot.lote_id,
            "hora": lot.saved_at,
            "dictamen": lot.verdict,
        }
        for spec in specs.outputs:
            row[spec.label] = round(lot.outputs.get(spec.key, float("nan")), spec.decimals)
        rows.append(row)
    return pd.DataFrame(rows)


def set_flash(message: str, kind: str = "success") -> None:
    st.session_state[FLASH_KEY] = {"message": message, "kind": kind}


def show_flash() -> None:
    flash = st.session_state.pop(FLASH_KEY, None)
    if not flash:
        return
    renderer = getattr(st, flash.get("kind", "success"), st.success)
    renderer(flash["message"])


def goto(page_id: str) -> None:
    pages = st.session_state.get(PAGES_KEY, {})
    page = pages.get(page_id)
    if page is not None:
        st.switch_page(page)
    else:  # pragma: no cover - solo si falta el registro de navegación
        st.rerun()
