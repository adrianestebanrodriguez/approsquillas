"""Pantalla 5 · Lotes masivos."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.batch import (
    MAX_BATCH_ROWS,
    predict_batch,
    read_batch_csv,
    summary_frame,
    template_csv,
    to_excel_bytes,
    top_causes,
    validate_batch,
)
from ui import state
from ui.components import page_header, section_title, source_note, style_figure
from ui.runtime import get_assets

VERDICT_COLORS = {"APROBADO": "#059669", "EN LÍMITE": "#d97706", "RECHAZADO": "#dc2626"}


def _read_upload(file, specs):
    name = file.name.lower()
    data = file.getvalue()
    if name.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(BytesIO(data), engine="openpyxl")
    return read_batch_csv(BytesIO(data), specs)


def _verdict_chart(results: pd.DataFrame) -> go.Figure:
    counts = results["dictamen"].value_counts()
    labels = ["APROBADO", "EN LÍMITE", "RECHAZADO"]
    values = [int(counts.get(label, 0)) for label in labels]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[VERDICT_COLORS[label] for label in labels],
            text=[str(value) for value in values],
            textposition="outside",
            hovertemplate="%{x}: %{y} lotes<extra></extra>",
        )
    )
    fig.update_layout(
        title="Dictamen de los lotes procesados",
        yaxis_title="Lotes",
        showlegend=False,
    )
    return style_figure(fig, height=300, legend=False)


def _compliance_frame(results: pd.DataFrame, specs) -> pd.DataFrame:
    rows = []
    for spec in specs.outputs:
        values = results[spec.key]
        if spec.lsl is None:
            inside = values <= spec.usl
        else:
            inside = values.between(spec.lsl, spec.usl)
        rows.append(
            {
                "Criterio": spec.label,
                "Media": round(float(values.mean()), spec.decimals),
                "Mínimo": round(float(values.min()), spec.decimals),
                "Máximo": round(float(values.max()), spec.decimals),
                "% en especificación": round(float(inside.mean()) * 100, 1),
                "Lotes fuera": int((~inside).sum()),
            }
        )
    return pd.DataFrame(rows)


def _display_frame(results: pd.DataFrame, specs) -> pd.DataFrame:
    columns = ["lote_id", "dictamen", "causas"]
    columns += [spec.key for spec in specs.outputs]
    columns += [f"estado_{spec.key}" for spec in specs.outputs]
    frame = results[columns].copy()
    rename = {
        "lote_id": "Lote",
        "dictamen": "Dictamen",
        "causas": "Causas",
        **{spec.key: spec.label for spec in specs.outputs},
        **{f"estado_{spec.key}": f"Estado · {spec.label}" for spec in specs.outputs},
    }
    return frame.rename(columns=rename)


def _stored_for(fingerprint: tuple) -> dict | None:
    stored = st.session_state.get(state.BATCH_KEY)
    if stored and stored.get("fingerprint") == fingerprint:
        return stored
    return None


def render() -> None:
    assets = get_assets()
    specs, model = assets.specs, assets.model
    state.ensure_state(specs)
    state.show_flash()

    page_header(
        "Lotes masivos",
        "Valida un archivo, predice cientos de lotes y descarga el resultado en Excel.",
        "Lotes",
    )

    top_left, top_right = st.columns([1.0, 1.0], gap="large")
    with top_left:
        st.markdown("##### 1 · Plantilla")
        st.caption(
            f"CSV separado por punto y coma con las {len(specs.inputs)} variables y un `lote_id` opcional."
        )
        st.download_button(
            "Descargar plantilla CSV",
            data=template_csv(specs),
            file_name="plantilla_lotes.csv",
            mime="text/csv",
            width="stretch",
        )
    with top_right:
        st.markdown("##### 2 · Archivo")
        uploaded = st.file_uploader(
            "Carga CSV o XLSX",
            type=["csv", "xlsx"],
            label_visibility="collapsed",
            help=f"Máximo {MAX_BATCH_ROWS:,} lotes por archivo.".replace(",", "."),
        )

    if uploaded is None:
        st.info("Descarga la plantilla, rellena tus lotes y súbela para comenzar.", icon="📄")
        if st.session_state.get(state.BATCH_KEY):
            st.session_state.pop(state.BATCH_KEY, None)
        return

    fingerprint = (uploaded.name, uploaded.size)
    try:
        frame = _read_upload(uploaded, specs)
    except Exception as exc:
        st.error(f"No se pudo leer «{uploaded.name}»: {exc}")
        return

    validation = validate_batch(frame, specs)
    stored = _stored_for(fingerprint)
    if stored is None and state.BATCH_KEY in st.session_state:
        st.session_state.pop(state.BATCH_KEY, None)

    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Filas en el archivo", f"{validation.n_input:,}".replace(",", "."))
    metric_b.metric("Filas válidas", f"{validation.n_valid:,}".replace(",", "."))
    metric_c.metric("Errores", len(validation.errors))
    metric_d.metric("Advertencias", len(validation.warnings))

    if validation.has_errors:
        st.error(
            f"{len(validation.errors)} filas o columnas no cumplen el contrato. "
            "Se excluirán del cálculo.",
            icon="⛔",
        )
        st.dataframe(validation.errors, hide_index=True, width="stretch", height=220)
    if not validation.warnings.empty:
        with st.expander(f"Advertencias ({len(validation.warnings)})", expanded=False):
            st.dataframe(validation.warnings, hide_index=True, width="stretch")

    if validation.n_valid == 0:
        st.warning("No quedan filas válidas para procesar. Corrige el archivo y vuelve a subirlo.")
        return

    st.markdown("##### 3 · Vista previa")
    st.dataframe(validation.clean.head(10), hide_index=True, width="stretch")

    if st.button("Procesar lotes", type="primary", width="stretch"):
        with st.spinner("Prediciendo lotes…"):
            results = predict_batch(model, specs, validation.clean)
            summary = summary_frame(results, specs)
        st.session_state[state.BATCH_KEY] = {
            "fingerprint": fingerprint,
            "results": results,
            "summary": summary,
            "validation": validation,
        }
        stored = st.session_state[state.BATCH_KEY]

    if not stored:
        return

    results: pd.DataFrame = stored["results"]
    summary: pd.DataFrame = stored["summary"]
    total = len(results)

    section_title("Resultado")
    approved = int((results["dictamen"] == "APROBADO").sum())
    warning = int((results["dictamen"] == "EN LÍMITE").sum())
    rejected = int((results["dictamen"] == "RECHAZADO").sum())

    chart_col, compliance_col = st.columns([1.0, 1.0], gap="large")
    with chart_col:
        st.plotly_chart(_verdict_chart(results), width="stretch", config={"displayModeBar": False})
        st.markdown(
            f"**{approved}** aprobados ({approved / total * 100:.1f} %) · "
            f"**{warning}** en límite ({warning / total * 100:.1f} %) · "
            f"**{rejected}** rechazados ({rejected / total * 100:.1f} %)."
        )
    with compliance_col:
        st.dataframe(
            _compliance_frame(results, specs),
            hide_index=True,
            width="stretch",
            column_config={
                "Media": st.column_config.NumberColumn(format="%.2f"),
                "Mínimo": st.column_config.NumberColumn(format="%.2f"),
                "Máximo": st.column_config.NumberColumn(format="%.2f"),
                "% en especificación": st.column_config.ProgressColumn(
                    format="%.1f %%", min_value=0.0, max_value=100.0
                ),
            },
        )

    causes = top_causes(results, top=8)
    if not causes.empty:
        with st.expander("Causas de rechazo más frecuentes", expanded=True):
            st.dataframe(causes, hide_index=True, width="stretch")

    section_title("Detalle de lotes", "Filtra por dictamen o descarga el libro completo.")
    filter_key = st.segmented_control(
        "Filtrar",
        options=["Todos", "APROBADO", "EN LÍMITE", "RECHAZADO"],
        default="Todos",
        key="batch_filter",
        label_visibility="collapsed",
    ) or "Todos"
    filtered = results if filter_key == "Todos" else results[results["dictamen"] == filter_key]
    st.caption(f"{len(filtered):,} lotes mostrados de {total:,}.".replace(",", "."))
    st.dataframe(
        _display_frame(filtered, specs),
        hide_index=True,
        width="stretch",
        height=460,
        column_config={
            "Lote": st.column_config.TextColumn(width="small"),
            "Causas": st.column_config.TextColumn(width="large"),
            **{
                spec.label: st.column_config.NumberColumn(format=f"%.{spec.decimals}f")
                for spec in specs.outputs
            },
        },
    )

    download_col, note_col = st.columns([1.0, 1.6], gap="large")
    with download_col:
        st.download_button(
            "Descargar resultados XLSX",
            data=to_excel_bytes(results, summary, specs),
            file_name=f"lotes_{uploaded.name.rsplit('.', 1)[0]}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with note_col:
        source_note(
            "El libro incluye las hojas Lotes, Resumen y Especificaciones. "
            f"Se procesaron {validation.n_valid:,} filas válidas de {validation.n_input:,} "
            "filas leídas."
        )

    with st.expander("Resumen técnico del lote de archivos", expanded=False):
        st.dataframe(summary, hide_index=True, width="stretch")
        st.caption(
            "Media y % de cumplimiento por criterio. El porcentaje de los criterios se calcula "
            "sobre las filas procesadas, no sobre las filas descartadas."
        )
