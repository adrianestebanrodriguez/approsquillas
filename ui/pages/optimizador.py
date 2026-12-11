"""Pantalla 2 · Optimizador inverso de formulación."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.formatting import status_meta
from core.optimize import OptimizationResult, optimize_formulation, pareto_sample
from core.predict import classify_status, predict_formulation
from core.specs import SpecSet
from ui import state
from ui.components import (
    page_header,
    section_title,
    source_note,
    style_figure,
)
from ui.runtime import get_assets

OPT_DEFAULTS = {"expansion_cm3_g": 1.5, "fracturabilidad_pct": 1.0, "defecto_sensorial": 1.0, "cv_tamano_pct": 1.0}


def _signature(weights: dict[str, float], locked: dict[str, float]) -> tuple:
    return (
        tuple(sorted((key, round(value, 2)) for key, value in weights.items())),
        tuple(sorted((key, round(value, 4)) for key, value in locked.items())),
    )


def _candidate_table(result: OptimizationResult, specs: SpecSet) -> pd.DataFrame:
    candidates = result.candidates
    rows = []
    for index, row in candidates.iterrows():
        item = {
            "#": index + 1,
            "Dictamen": row["dictamen"],
            "Objetivo": round(float(row["score"]), 5),
            "Distancia": round(float(row["distancia"]) * 100, 2),
        }
        for spec in specs.outputs:
            item[spec.label] = round(float(row[spec.key]), spec.decimals)
        rows.append(item)
    return pd.DataFrame(rows)


def _pareto_figure(
    model,
    specs: SpecSet,
    x_key: str,
    y_key: str,
    current: dict[str, float],
    best: dict[str, float],
) -> go.Figure:
    data = pareto_sample(model, specs, x_key, y_key, n=2500)
    x_spec = specs.get_output(x_key)
    y_spec = specs.get_output(y_key)
    current_pred = predict_formulation(model, specs, current, with_uncertainty=False)
    best_pred = predict_formulation(model, specs, best, with_uncertainty=False)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data.loc[~data["pareto"], "x"],
            y=data.loc[~data["pareto"], "y"],
            mode="markers",
            marker=dict(size=4, color="#cbd5e1", opacity=0.55),
            name="Muestreo",
            hoverinfo="skip",
        )
    )
    front = data[data["pareto"]].sort_values("x")
    fig.add_trace(
        go.Scatter(
            x=front["x"],
            y=front["y"],
            mode="lines+markers",
            line=dict(color="#f59e0b", width=2),
            marker=dict(size=6, color="#f59e0b"),
            name="Frente de Pareto",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_pred.get(x_key).value],
            y=[current_pred.get(y_key).value],
            mode="markers",
            marker=dict(size=15, color="#dc2626", symbol="x"),
            name="Lote actual",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[best_pred.get(x_key).value],
            y=[best_pred.get(y_key).value],
            mode="markers",
            marker=dict(size=15, color="#059669", symbol="star"),
            name="Mejor propuesta",
        )
    )

    if x_spec.lsl is not None and x_spec.usl is not None:
        fig.add_vrect(
            x0=x_spec.lsl, x1=x_spec.usl, fillcolor="#dcfce7", opacity=0.35, line_width=0
        )
    elif x_spec.usl is not None:
        fig.add_vline(x=x_spec.usl, line=dict(color="#16a34a", dash="dot"))
    if y_spec.lsl is not None and y_spec.usl is not None:
        fig.add_hrect(
            y0=y_spec.lsl, y1=y_spec.usl, fillcolor="#dcfce7", opacity=0.35, line_width=0
        )
    elif y_spec.usl is not None:
        fig.add_hline(y=y_spec.usl, line=dict(color="#16a34a", dash="dot"))

    fig.update_layout(
        xaxis_title=f"{x_spec.label} ({x_spec.unit})",
        yaxis_title=f"{y_spec.label} ({y_spec.unit})",
        title="Cumplimiento simultáneo · zona verde = dentro de ficha",
    )
    return style_figure(fig, height=430)


def render() -> None:
    assets = get_assets()
    specs, model = assets.specs, assets.model
    state.ensure_state(specs)
    state.show_flash()
    current = state.formulation(specs)

    page_header(
        "Optimizador de formulación",
        "Define prioridades, bloquea lo que no puedes cambiar y busca la mejor combinación alcanzable.",
        "Optimizador",
    )

    left, right = st.columns([1.0, 2.0], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("##### Prioridades")
            st.caption("Peso 0 = ignorar el criterio. Peso 5 = prioridad máxima.")
            weights: dict[str, float] = {}
            for spec in specs.outputs:
                weights[spec.key] = st.slider(
                    spec.label,
                    min_value=0.0,
                    max_value=5.0,
                    value=float(OPT_DEFAULTS.get(spec.key, 1.0)),
                    step=0.5,
                    key=f"opt_w_{spec.key}",
                    help=spec.help or None,
                )

            st.markdown("##### Variables bloqueadas")
            locked_keys = st.multiselect(
                "Mantener fijas",
                options=specs.input_keys,
                format_func=lambda key: specs.get_input(key).label,
                key="opt_locked",
                help="Útil cuando una materia prima está comprometida o el horno no se puede mover.",
            )
            locked: dict[str, float] = {}
            for key in locked_keys:
                spec = specs.get_input(key)
                widget = f"opt_lock::{key}"
                current_value = float(
                    st.session_state.get(widget, float(current[key]))
                )
                st.session_state[widget] = min(
                    max(current_value, float(spec.domain_min)), float(spec.domain_max)
                )
                locked[key] = st.number_input(
                    spec.label_with_unit,
                    min_value=float(spec.domain_min),
                    max_value=float(spec.domain_max),
                    step=float(spec.step),
                    format=f"%.{spec.decimals}f",
                    key=widget,
                )

            st.divider()
            run = st.button("Ejecutar optimización", type="primary", width="stretch")
            st.caption("Búsqueda evolutiva + refinamiento local. Tarda entre 5 y 10 segundos.")

    signature = _signature(weights, locked)

    if run:
        with st.spinner("Explorando formulaciones y refinando la mejor zona…"):
            result = optimize_formulation(
                model, specs, current=current, weights=weights, locked=locked
            )
        st.session_state[state.OPT_KEY] = {
            "result": result,
            "signature": signature,
            "created_at": datetime.now().strftime("%H:%M:%S"),
        }

    stored = st.session_state.get(state.OPT_KEY)
    with right:
        if not stored:
            st.info(
                "Configura tus prioridades y pulsa **Ejecutar optimización**. "
                "El resultado incluye cinco propuestas distintas, no cinco copias de la misma."
            )
            return

        result: OptimizationResult = stored["result"]
        if stored["signature"] != signature:
            st.warning(
                "Los pesos o las variables bloqueadas cambiaron después de la última ejecución. "
                "Vuelve a ejecutar para actualizar el resultado.",
                icon="⚠️",
            )

        best = result.best
        st.caption(
            f"Última ejecución a las {stored['created_at']} · semilla {result.seed} · "
            f"{result.evaluations:,} evaluaciones".replace(",", ".")
        )

        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("Objetivo del lote actual", f"{result.current_score:.4f}")
        metric_b.metric(
            "Objetivo de la propuesta",
            f"{result.best_score:.4f}",
            delta=f"{result.best_score - result.current_score:+.4f}",
            delta_color="inverse",
        )
        metric_c.metric("Mejora estimada", f"{result.improvement_pct:.1f} %")

        st.markdown("##### Mejor propuesta")
        best_left, best_right = st.columns([1.25, 1.0], gap="large")
        with best_left:
            rows = []
            for key, value in best["inputs"].items():
                spec = specs.get_input(key)
                rows.append(
                    {
                        "Variable": spec.label,
                        "Valor": round(value, spec.decimals),
                        "Unidad": spec.unit,
                        "Actual": round(current[key], spec.decimals),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with best_right:
            rows = []
            for spec in specs.outputs:
                value = best["predictions"][spec.key]
                rows.append(
                    {
                        "Criterio": spec.label,
                        "Valor": round(value, spec.decimals),
                        "Objetivo": spec.target,
                        "Estado": status_meta(classify_status(spec, value))["label"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.markdown(
                f"**Dictamen estimado: {best['verdict']}**  \n"
                f"Distancia ponderada: {best['distance'] * 100:.1f} % del rango.",
            )
            if st.button("Aplicar mejor propuesta al simulador", type="primary", width="stretch"):
                state.apply_formulation(specs, best["inputs"])
                state.set_flash(
                    "La mejor propuesta del optimizador se cargó en el simulador.", "success"
                )
                state.goto("simulador")

        section_title(
            "Propuestas alternativas",
            "Selecciona otra formulación viable para verla o aplicarla.",
        )
        table = _candidate_table(result, specs)
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "#": st.column_config.NumberColumn(width="small"),
                "Objetivo": st.column_config.NumberColumn(format="%.4f", help="Menor es mejor."),
                "Distancia": st.column_config.NumberColumn(format="%.1f %%"),
            },
        )

        options = list(range(len(result.candidates)))
        choice = st.selectbox(
            "Candidato",
            options=options,
            format_func=lambda index: (
                f"#{index + 1} · {result.candidates.iloc[index]['dictamen']} · "
                f"objetivo {result.candidates.iloc[index]['score']:.4f}"
            ),
            key="opt_choice",
        )
        if st.button("Aplicar candidato al simulador", width="stretch"):
            values = {
                spec.key: float(result.candidates.iloc[choice][spec.key])
                for spec in specs.inputs
            }
            state.apply_formulation(specs, values)
            state.set_flash(
                f"Candidato #{choice + 1} cargado en el simulador.", "success"
            )
            state.goto("simulador")

        with st.expander("Formulaciones completas de los cinco candidatos", expanded=False):
            columns = specs.input_keys + specs.output_keys
            frame = result.candidates[columns].copy()
            frame = frame.rename(
                columns={
                    **{spec.key: spec.label for spec in specs.inputs},
                    **{spec.key: f"→ {spec.label}" for spec in specs.outputs},
                }
            )
            st.dataframe(frame, hide_index=True, width="stretch")

        section_title(
            "Frente de Pareto",
            "Cada punto es un lote simulado. El frente son las combinaciones no dominadas.",
        )
        x_col, y_col = st.columns(2)
        with x_col:
            x_key = st.selectbox(
                "Eje X",
                options=specs.output_keys,
                index=0,
                format_func=lambda key: specs.get_output(key).label,
                key="opt_pareto_x",
            )
        with y_col:
            y_key = st.selectbox(
                "Eje Y",
                options=specs.output_keys,
                index=min(3, len(specs.outputs) - 1),
                format_func=lambda key: specs.get_output(key).label,
                key="opt_pareto_y",
            )
        fig = _pareto_figure(model, specs, x_key, y_key, current, best["inputs"])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        source_note(
            "El frente se calcula sobre 2.500 lotes aleatorios del dominio. La zona verde "
            "marca la ventana de especificación; la estrella verde es la propuesta aplicada."
        )
