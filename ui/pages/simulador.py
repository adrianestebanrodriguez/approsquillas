"""Pantalla 1 · Simulador de lote."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from core.formatting import fmt, status_meta
from core.predict import predict_formulation
from core.report import build_report
from core.sensitivity import local_drivers
from core.specs import SpecSet
from ui import state
from ui.components import (
    output_cards,
    output_detail_frame,
    page_header,
    section_title,
    source_note,
    verdict_banner,
)
from ui.runtime import get_assets

PRESETS = [
    "Óptimo de ficha",
    "Límite inferior (LSL)",
    "Límite superior (USL)",
    "Aleatorio",
    "Último lote guardado",
]


def _preset_values(specs: SpecSet, preset: str) -> dict[str, float]:
    if preset.startswith("Óptimo"):
        return specs.target_vector()
    if preset.startswith("Límite inferior"):
        return {spec.key: spec.lsl for spec in specs.inputs if spec.lsl is not None}
    if preset.startswith("Límite superior"):
        return {spec.key: spec.usl for spec in specs.inputs if spec.usl is not None}
    if preset.startswith("Aleatorio"):
        nonce = int(st.session_state.get(state.NONCE_KEY, 0)) + 1
        st.session_state[state.NONCE_KEY] = nonce
        return state.random_formulation(specs, seed=nonce * 7919)
    last = state.last_lot()
    if last is not None:
        return dict(last.values)
    st.session_state["_orp_preset_warning"] = (
        "Todavía no hay lotes guardados en esta sesión."
    )
    return specs.target_vector()


def _apply_preset(specs: SpecSet, preset: str) -> None:
    state.apply_formulation(specs, _preset_values(specs, preset))


def _load_lot(specs: SpecSet, lote_id: str) -> None:
    for lot in state.history():
        if lot.lote_id == lote_id:
            state.apply_formulation(specs, lot.values)
            st.session_state[state.FLASH_KEY] = {
                "message": f"Lote {lote_id} cargado en el simulador.",
                "kind": "success",
            }
            return


def _drivers_frame(model, specs: SpecSet, values: dict[str, float], output_key: str) -> pd.DataFrame:
    data = local_drivers(model, specs, values, output_key, pct=0.10, top=3)
    rows = []
    for _, row in data.iterrows():
        output = specs.get_output(output_key)
        rows.append(
            {
                "Variable": row["label"],
                "−10 % del dominio": round(float(row["down_output"]), output.decimals),
                "+10 % del dominio": round(float(row["up_output"]), output.decimals),
                "Efecto": round(float(row["delta"]), output.decimals),
            }
        )
    return pd.DataFrame(rows)


def _distance_frame(result) -> pd.DataFrame:
    rows = []
    for output in result.outputs:
        span = output.spec.span
        rows.append(
            {
                "Criterio": output.spec.label,
                "Valor": round(output.value, output.spec.decimals),
                "Objetivo": output.spec.target,
                "Distancia al objetivo (%)": round(
                    abs(output.value - output.spec.target) / span * 100, 1
                ),
                "Margen al límite (%)": round(output.margin * 100, 1),
                "Estado": status_meta(output.status)["label"],
            }
        )
    return pd.DataFrame(rows)


def _render_inputs(specs: SpecSet) -> dict[str, float]:
    st.markdown("##### Formulación y proceso")
    preset = st.selectbox(
        "Preset",
        options=PRESETS,
        key="sim_preset",
        label_visibility="collapsed",
    )
    st.button(
        "Aplicar preset",
        on_click=_apply_preset,
        args=(specs, preset),
        width="stretch",
    )

    warning = st.session_state.pop("_orp_preset_warning", None)
    if warning:
        st.warning(warning, icon="⚠️")

    for group in specs.groups:
        st.markdown(
            f'<div class="orp-eyebrow" style="margin:14px 0 2px 0">{group}</div>',
            unsafe_allow_html=True,
        )
        for spec in specs.inputs:
            if spec.group != group:
                continue
            st.slider(
                spec.label_with_unit,
                min_value=float(spec.domain_min),
                max_value=float(spec.domain_max),
                step=float(spec.step),
                format=f"%.{spec.decimals}f",
                key=state.widget_key(spec.key),
                help=spec.help or None,
            )
            low = fmt(spec.lsl, spec.decimals) if spec.lsl is not None else "—"
            high = fmt(spec.usl, spec.decimals) if spec.usl is not None else "—"
            st.markdown(
                f'<div class="orp-note" style="margin:-10px 0 8px 2px">'
                f"Ficha {low} – {high} · objetivo {fmt(spec.target, spec.decimals)} {spec.unit}</div>",
                unsafe_allow_html=True,
            )
    return state.capture_widgets(specs)


def render() -> None:
    assets = get_assets()
    specs, model, metadata = assets.specs, assets.model, assets.metadata
    state.ensure_state(specs)
    state.show_flash()

    page_header(
        "Simulador de lote",
        "Ajusta materias primas, formulación y horneado para estimar el dictamen del lote.",
        "Simulador",
    )

    left, right = st.columns([0.95, 2.05], gap="large")

    with left:
        with st.container(border=True):
            values = _render_inputs(specs)

    prediction = predict_formulation(model, specs, values, with_uncertainty=True)

    with right:
        if prediction.input_warnings:
            st.warning(
                "\n".join(f"- {item}" for item in prediction.input_warnings),
                icon="⚠️",
            )

        verdict_banner(prediction)
        output_cards(prediction)

        section_title("Detalle por criterio")
        st.dataframe(
            output_detail_frame(prediction),
            hide_index=True,
            width="stretch",
            column_config={
                "Valor": st.column_config.NumberColumn(format="%.2f"),
                "Objetivo": st.column_config.NumberColumn(format="%.2f"),
                "Mínimo": st.column_config.NumberColumn(format="%.2f"),
                "Máximo": st.column_config.NumberColumn(format="%.2f"),
                "± Dispersión": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        source_note(
            "La dispersión combina la variación entre árboles del modelo y el error "
            "residual estimado en test. Es una señal de estabilidad, no un intervalo de confianza."
        )

        section_title(
            "¿Por qué?",
            "Distancia de cada salida a su objetivo y palancas que más la mueven.",
        )
        focus_key = st.selectbox(
            "Criterio a explicar",
            options=specs.output_keys,
            format_func=lambda key: specs.get_output(key).label,
            key="sim_focus",
        )
        dist_col, drivers_col = st.columns([1.05, 1.0], gap="large")
        with dist_col:
            st.dataframe(
                _distance_frame(prediction),
                hide_index=True,
                width="stretch",
                column_config={
                    "Valor": st.column_config.NumberColumn(format="%.2f"),
                    "Objetivo": st.column_config.NumberColumn(format="%.2f"),
                    "Distancia al objetivo (%)": st.column_config.ProgressColumn(
                        format="%.1f %%", min_value=0.0, max_value=100.0
                    ),
                    "Margen al límite (%)": st.column_config.NumberColumn(format="%.0f %%"),
                },
            )
        with drivers_col:
            st.dataframe(
                _drivers_frame(model, specs, values, focus_key),
                hide_index=True,
                width="stretch",
                column_config={
                    "−10 % del dominio": st.column_config.NumberColumn(format="%.2f"),
                    "+10 % del dominio": st.column_config.NumberColumn(format="%.2f"),
                    "Efecto": st.column_config.NumberColumn(format="%+.2f"),
                },
            )

        section_title("Guardar y compartir")
        action_left, action_right = st.columns([1.0, 1.0], gap="large")
        default_id = f"L-{datetime.now():%Y%m%d}-{len(state.history()) + 1:03d}"
        with action_left:
            lote_id = st.text_input("Identificador del lote", value=default_id, key="sim_lote_id")
            if st.button("Guardar lote en el historial", width="stretch"):
                lot = state.save_lot(specs, values, prediction, lote_id=lote_id)
                st.toast(f"Lote {lot.lote_id} guardado con dictamen {lot.verdict}.", icon="💾")
        with action_right:
            st.caption(
                "El reporte es un HTML autocontenido: se abre sin conexión y conserva "
                "versión de modelo, especificaciones, causas y dispersión."
            )
            report = build_report(
                prediction, specs, metadata, values, lote_id, generated_at=datetime.now()
            )
            st.download_button(
                "Descargar reporte HTML",
                data=report,
                file_name=f"reporte_{lote_id or 'lote'}.html",
                mime="text/html",
                width="stretch",
            )

    items = state.history()
    with st.expander(f"Historial de la sesión ({len(items)} lotes)", expanded=False):
        if not items:
            st.caption("Aún no has guardado lotes en esta sesión.")
        else:
            st.dataframe(state.history_frame(specs), hide_index=True, width="stretch")
            selected = st.selectbox(
                "Cargar un lote",
                options=[lot.lote_id for lot in items],
                key="sim_load_lot",
                format_func=lambda lote: next(
                    (
                        f"{lote} · {lot.verdict} · {lot.saved_at}"
                        for lot in items
                        if lot.lote_id == lote
                    ),
                    lote,
                ),
            )
            st.button(
                "Cargar en el simulador",
                on_click=_load_lot,
                args=(specs, selected),
            )
