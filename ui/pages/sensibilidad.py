"""Pantalla 3 · Análisis de sensibilidad."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.formatting import fmt
from core.predict import predict_formulation
from core.sensitivity import surface_2d, sweep_1d, tornado_data
from core.specs import SpecSet
from ui import state
from ui.components import page_header, source_note, style_figure
from ui.runtime import get_assets


def _output_selector(specs: SpecSet, key: str, default: int = 0) -> str:
    return st.selectbox(
        "Criterio de salida",
        options=specs.output_keys,
        index=default,
        format_func=lambda item: specs.get_output(item).label,
        key=key,
    )


def _band_shapes(fig: go.Figure, spec, axis: str) -> None:
    if spec.lsl is not None and spec.usl is not None:
        if axis == "y":
            fig.add_hrect(
                y0=spec.lsl, y1=spec.usl, fillcolor="#dcfce7", opacity=0.35, line_width=0
            )
        else:
            fig.add_vrect(
                x0=spec.lsl, x1=spec.usl, fillcolor="#dcfce7", opacity=0.35, line_width=0
            )
    elif spec.usl is not None:
        if axis == "y":
            fig.add_hline(y=spec.usl, line=dict(color="#16a34a", dash="dot"))
        else:
            fig.add_vline(x=spec.usl, line=dict(color="#16a34a", dash="dot"))


def _tornado_tab(model, specs: SpecSet, values: dict[str, float]) -> None:
    output_key = _output_selector(specs, "sens_tornado_output")
    output = specs.get_output(output_key)
    base = predict_formulation(model, specs, values, with_uncertainty=False).get(output_key)

    data = tornado_data(model, specs, values, output_key, pct=0.10)
    top = data.iloc[0]
    data = data.iloc[::-1]  # mayor impacto arriba en barh

    fig = go.Figure(
        go.Bar(
            x=data["delta"],
            y=data["label"],
            orientation="h",
            marker=dict(
                color=data["delta"],
                colorscale=[[0, "#ef4444"], [0.5, "#e5e7eb"], [1, "#0f766e"]],
                cmin=-float(data["impact"].max() or 1),
                cmax=float(data["impact"].max() or 1),
                line=dict(width=0),
                showscale=False,
            ),
            customdata=np.stack(
                [
                    data["down_value"],
                    data["up_value"],
                    data["down_output"],
                    data["up_output"],
                ],
                axis=1,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "−10 %: %{customdata[0]:.2f} → %{customdata[2]:.3f}<br>"
                "+10 %: %{customdata[1]:.2f} → %{customdata[3]:.3f}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line=dict(color="#94a3b8", width=1))
    fig.update_layout(
        xaxis_title=f"Cambio en {output.label} ({output.unit})",
        yaxis_title="",
        title=f"Tornado ±10 % del dominio · base {fmt(base.value, output.decimals)} {output.unit}",
    )
    st.plotly_chart(style_figure(fig, height=420), width="stretch", config={"displayModeBar": False})

    direction = "aumenta" if top["delta"] > 0 else "disminuye"
    st.markdown(
        f"**Lectura:** la palanca dominante es *{top['label']}*. Moverla de "
        f"{fmt(top['down_value'], 2)} a {fmt(top['up_value'], 2)} {direction} "
        f"{output.label.lower()} en {fmt(abs(top['delta']), output.decimals)} {output.unit}."
    )
    source_note(
        "Cada barra mueve solo esa variable ±10 % de su dominio de entrenamiento; "
        "el resto queda en la formulación actual. Los efectos no son aditivos."
    )


def _sweep_tab(model, specs: SpecSet, values: dict[str, float]) -> None:
    columns = st.columns(2)
    with columns[0]:
        input_key = st.selectbox(
            "Variable a barrer",
            options=specs.input_keys,
            index=specs.input_keys.index("temp_horno_c") if "temp_horno_c" in specs.input_keys else 0,
            format_func=lambda key: specs.get_input(key).label,
            key="sens_sweep_input",
        )
    with columns[1]:
        output_key = _output_selector(specs, "sens_sweep_output")

    spec = specs.get_input(input_key)
    output = specs.get_output(output_key)
    data = sweep_1d(model, specs, values, input_key, output_key, n=80)
    current = predict_formulation(model, specs, values, with_uncertainty=False).get(output_key)

    fig = go.Figure()
    _band_shapes(fig, output, "y")
    fig.add_trace(
        go.Scatter(
            x=data["x"],
            y=data["y"],
            mode="lines",
            line=dict(color="#0f766e", width=3),
            name=output.label,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[values[input_key]],
            y=[current.value],
            mode="markers",
            marker=dict(size=14, color="#111827", symbol="diamond"),
            name="Formulación actual",
        )
    )
    fig.add_hline(y=output.target, line=dict(color="#94a3b8", dash="dash", width=1))
    fig.update_layout(
        xaxis_title=f"{spec.label} ({spec.unit})",
        yaxis_title=f"{output.label} ({output.unit})",
        title=f"Barrido de {spec.label} manteniendo el resto constante",
    )
    st.plotly_chart(style_figure(fig, height=420), width="stretch", config={"displayModeBar": False})
    st.dataframe(
        data.rename(columns={"x": spec.label_with_unit, "y": output.label_with_unit}).iloc[::8],
        hide_index=True,
        width="stretch",
    )
    source_note(
        "La banda verde es la ventana de especificación de la salida. La línea gris es el objetivo. "
        "El barrido aísla una variable: en la práctica hay acoplamientos."
    )


def _surface_tab(model, specs: SpecSet, values: dict[str, float]) -> None:
    columns = st.columns(3)
    with columns[0]:
        x_key = st.selectbox(
            "Eje X",
            options=specs.input_keys,
            index=0,
            format_func=lambda key: specs.get_input(key).label,
            key="sens_x",
        )
    with columns[1]:
        y_key = st.selectbox(
            "Eje Y",
            options=specs.input_keys,
            index=min(8, len(specs.input_keys) - 1),
            format_func=lambda key: specs.get_input(key).label,
            key="sens_y",
        )
    with columns[2]:
        output_key = _output_selector(specs, "sens_surface_output")

    if x_key == y_key:
        st.warning("Elige dos variables distintas para el mapa.", icon="⚠️")
        return

    x_spec = specs.get_input(x_key)
    y_spec = specs.get_input(y_key)
    output = specs.get_output(output_key)
    surface = surface_2d(model, specs, values, x_key, y_key, output_key, n=48)

    color_scale = "RdYlGn" if not output.lower_is_better else "RdYlGn_r"
    fig = go.Figure(
        go.Heatmap(
            x=surface["x"],
            y=surface["y"],
            z=surface["z"],
            colorscale=color_scale,
            colorbar=dict(title=output.unit or output.label, thickness=12),
            hovertemplate=(
                f"{x_spec.label}: %{{x:.2f}}<br>{y_spec.label}: %{{y:.2f}}<br>"
                f"{output.label}: %{{z:.3f}}<extra></extra>"
            ),
        )
    )
    for limit in (output.lsl, output.usl):
        if limit is not None:
            boundary = (surface["z"] >= float(limit)).astype(float)
            fig.add_trace(
                go.Contour(
                    x=surface["x"],
                    y=surface["y"],
                    z=boundary,
                    contours=dict(
                        coloring="lines",
                        showlines=True,
                        start=0.5,
                        end=0.5,
                        size=1.0,
                    ),
                    line=dict(color="#111827", width=2, dash="dash"),
                    showscale=False,
                    hoverinfo="skip",
                    name=f"Límite {fmt(limit, output.decimals)}",
                )
            )
    fig.add_trace(
        go.Scatter(
            x=[values[x_key]],
            y=[values[y_key]],
            mode="markers",
            marker=dict(size=14, color="#2563eb", symbol="x"),
            name="Actual",
        )
    )
    fig.update_layout(
        xaxis_title=f"{x_spec.label} ({x_spec.unit})",
        yaxis_title=f"{y_spec.label} ({y_spec.unit})",
        title=f"Mapa 2D de {output.label} · línea negra = límite de ficha",
    )
    st.plotly_chart(style_figure(fig, height=470, legend=False), width="stretch", config={"displayModeBar": False})
    source_note(
        f"Las demás variables quedan en la formulación actual. El color sigue el sentido del criterio: "
        f"{'más verde = mejor' if not output.lower_is_better else 'más verde = menor valor'}. "
        "Las líneas negras marcan los límites LSL/USL."
    )


def render() -> None:
    assets = get_assets()
    specs, model = assets.specs, assets.model
    state.ensure_state(specs)
    state.show_flash()
    current = state.formulation(specs)

    page_header(
        "Análisis de sensibilidad",
        "Descubre qué variable manda, cuánto mueve cada criterio y dónde está la zona aprobada.",
        "Sensibilidad",
    )

    tabs = st.tabs(["Tornado ±10 %", "Barrido 1D", "Mapa 2D"])
    with tabs[0]:
        _tornado_tab(model, specs, current)
    with tabs[1]:
        _sweep_tab(model, specs, current)
    with tabs[2]:
        _surface_tab(model, specs, current)
