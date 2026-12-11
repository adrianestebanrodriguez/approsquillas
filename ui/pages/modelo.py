"""Pantalla 6 · Transparencia del modelo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import MODEL_PATH
from core.formatting import fmt, status_meta
from core.predict import classify_status, predict_formulation
from ui import state
from ui.components import page_header, section_title, source_note, style_figure
from ui.runtime import get_assets, get_test_sample


def _metrics_frame(metadata: dict, specs) -> pd.DataFrame:
    rows = []
    for spec in specs.outputs:
        test = metadata.get("metrics", {}).get(spec.key, {})
        domain = metadata.get("metrics_domain", {}).get(spec.key, {})
        rows.append(
            {
                "Criterio": spec.label,
                "R² test": test.get("r2"),
                "MAE test": test.get("mae"),
                "RMSE test": test.get("rmse"),
                "% en spec (test)": test.get("pct_in_spec"),
                "R² dominio": domain.get("r2"),
                "% en spec (dominio)": domain.get("pct_in_spec"),
            }
        )
    return pd.DataFrame(rows)


def _importance_figure(metadata: dict, specs) -> go.Figure:
    importances = metadata.get("feature_importances", {})
    rows = [
        (specs.get_input(key).label, float(value))
        for key, value in importances.items()
        if key in specs.input_map
    ]
    rows.sort(key=lambda item: item[1])
    frame = pd.DataFrame(rows, columns=["Variable", "Importancia"])
    fig = go.Figure(
        go.Bar(
            x=frame["Importancia"],
            y=frame["Variable"],
            orientation="h",
            marker_color="#0f766e",
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Importancia relativa",
        yaxis_title="",
        title="Importancia de variables del modelo",
    )
    fig.update_xaxes(tickformat=".0%")
    return style_figure(fig, height=420, legend=False)


def _parity_figure(sample: pd.DataFrame, specs, output_key: str) -> go.Figure:
    spec = specs.get_output(output_key)
    true = sample[f"true_{output_key}"].to_numpy()
    pred = sample[f"pred_{output_key}"].to_numpy()
    low = float(min(true.min(), pred.min()))
    high = float(max(true.max(), pred.max()))

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=true,
            y=pred,
            mode="markers",
            marker=dict(size=4, color="#0f766e", opacity=0.55),
            name="Lotes de test",
            hovertemplate="real %{x:.3f}<br>predicho %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            line=dict(color="#94a3b8", dash="dash"),
            name="Paridad perfecta",
        )
    )
    fig.update_layout(
        xaxis_title=f"{spec.label} real ({spec.unit})",
        yaxis_title=f"{spec.label} predicho ({spec.unit})",
        title="Paridad predicho vs real (muestra de test)",
    )
    return style_figure(fig, height=380)



def _residual_figure(sample: pd.DataFrame, specs, output_key: str) -> go.Figure:
    spec = specs.get_output(output_key)
    residual = (
        sample[f"true_{output_key}"].to_numpy() - sample[f"pred_{output_key}"].to_numpy()
    )
    fig = go.Figure(
        go.Histogram(
            x=residual,
            nbinsx=40,
            marker_color="#0f766e",
            opacity=0.85,
            hovertemplate="residual %{x:.2f}<br>%{y} lotes<extra></extra>",
        )
    )
    fig.add_vline(x=0, line=dict(color="#111827", width=1))
    fig.update_layout(
        xaxis_title=f"Residual (real − predicho) · {spec.unit}",
        yaxis_title="Lotes",
        title="Distribución de residuales",
    )
    return style_figure(fig, height=320, legend=False)


def render() -> None:
    assets = get_assets()
    specs, model, metadata = assets.specs, assets.model, assets.metadata
    state.ensure_state(specs)
    state.show_flash()

    page_header(
        "Modelo y trazabilidad",
        "Todo lo necesario para defender un resultado: métricas, paridad, versión y límites.",
        "Modelo",
    )

    st.warning(
        metadata.get(
            "disclaimer",
            "Modelo entrenado con datos sintéticos. No sustituye validación experimental.",
        ),
        icon="⚠️",
    )
    if metadata.get("model_rebuilt"):
        st.info(
            "El modelo publicado no era compatible con la versión de scikit-learn de este "
            "servidor, así que esta instancia lo reconstruyó con el mismo dataset, semilla e "
            "hiperparámetros; las métricas de test y la importancia se recalcularon aquí. "
            "Las métricas de dominio y la muestra de paridad son del paquete original.",
            icon="🔧",
        )

    ficha_col, metrics_col = st.columns([1.0, 1.55], gap="large")
    with ficha_col:
        section_title("Ficha técnica")
        model_size = MODEL_PATH.stat().st_size / 1e6 if MODEL_PATH.exists() else 0.0
        rows = [
            ("Arquitectura", "Híbrido lineal + RandomForest de residuales"),
            ("Versión de la app", metadata.get("app_version", "—")),
            ("Versión del modelo", metadata.get("model_version", "—")),
            ("Entrenado", metadata.get("trained_at", "—")),
            ("scikit-learn", metadata.get("sklearn_version", "—")),
            ("Python", metadata.get("python_version", "—")),
            ("Semilla", str(metadata.get("seed", "—"))),
            ("Lotes sintéticos", f"{metadata.get('n_samples', 0):,}".replace(",", ".")),
            (
                "Partición",
                f"{metadata.get('n_train', 0):,} train / {metadata.get('n_test', 0):,} test".replace(
                    ",", "."
                ),
            ),
            ("Tamaño del modelo", f"{model_size:.1f} MB"),
            ("Hash del dataset", str(metadata.get("dataset_hash", "—"))[:16]),
            ("Hash del modelo", str(metadata.get("model_hash") or "—")[:16]),
            ("Especificaciones", f"v{specs.version} · {specs.updated_at}"),
        ]
        body = "".join(
            f"<tr><td style='color:#6b7280;padding:5px 12px 5px 0;white-space:nowrap'>{key}</td>"
            f"<td style='padding:5px 0;font-variant-numeric:tabular-nums'>{value}</td></tr>"
            for key, value in rows
        )
        st.markdown(f"<table style='font-size:0.82rem'>{body}</table>", unsafe_allow_html=True)

        section_title("Reproducibilidad")
        source_note(
            "El dataset, el modelo, las especificaciones y los metadatos se regeneran con la "
            "misma semilla. Cualquier cambio de ficha queda versionado en assets/specs.json."
        )
        with st.expander("Ver comandos de reconstrucción"):
            st.code(
                "python scripts/build_assets.py --force\npython -m pytest tests -q",
                language="bash",
            )
            st.caption(
                "El primero regenera dataset, modelo, ficha y metadatos; el segundo ejecuta "
                "la batería de pruebas."
            )

    with metrics_col:
        section_title("Desempeño por criterio")
        st.dataframe(
            _metrics_frame(metadata, specs),
            hide_index=True,
            width="stretch",
            column_config={
                "R² test": st.column_config.NumberColumn(format="%.3f"),
                "MAE test": st.column_config.NumberColumn(format="%.3f"),
                "RMSE test": st.column_config.NumberColumn(format="%.3f"),
                "% en spec (test)": st.column_config.NumberColumn(format="%.1f %%"),
                "R² dominio": st.column_config.NumberColumn(format="%.3f"),
                "% en spec (dominio)": st.column_config.NumberColumn(format="%.1f %%"),
            },
        )
        source_note(
            "Test = 20 % de los lotes sintéticos reservados. Dominio = 4.000 lotes uniformes "
            "en toda la caja de entrenamiento, incluidas las colas. R² mide ajuste; el % en "
            "spec mide utilidad operativa."
        )

    section_title(
        "Cumplimiento en el óptimo de la ficha",
        "Predicción del modelo en el vector exacto de objetivos. Si aquí falla, la ficha es inalcanzable.",
    )
    result = predict_formulation(model, specs, specs.target_vector(), with_uncertainty=True)
    rows = []
    for output in result.outputs:
        spec = output.spec
        rows.append(
            {
                "Criterio": spec.label,
                "Objetivo de ficha": spec.target,
                "Predicción": round(output.value, spec.decimals),
                "Diferencia": round(output.value - spec.target, spec.decimals),
                "Banda": (
                    f"{fmt(spec.lsl, spec.decimals)} – {fmt(spec.usl, spec.decimals)}"
                    if spec.lsl is not None
                    else f"≤ {fmt(spec.usl, spec.decimals)}"
                ),
                "Estado": status_meta(classify_status(spec, output.value))["label"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Objetivo de ficha": st.column_config.NumberColumn(format="%.2f"),
            "Predicción": st.column_config.NumberColumn(format="%.2f"),
            "Diferencia": st.column_config.NumberColumn(format="%+.2f"),
        },
    )
    st.markdown(f"**Dictamen estimado en el óptimo: {result.verdict}**")

    chart_col, parity_col = st.columns([1.0, 1.0], gap="large")
    with chart_col:
        st.plotly_chart(
            _importance_figure(metadata, specs),
            width="stretch",
            config={"displayModeBar": False},
        )
    with parity_col:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Variable": specs.get_input(key).label,
                        "Importancia": round(float(value) * 100, 1),
                    }
                    for key, value in metadata.get("feature_importances", {}).items()
                    if key in specs.input_map
                ]
            ).sort_values("Importancia", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={"Importancia": st.column_config.ProgressColumn(
                format="%.1f %%", min_value=0.0, max_value=100.0
            )},
        )

    section_title("Paridad y residuales", "Muestra reservada de test incluida en los assets.")
    sample = get_test_sample()
    if sample.empty:
        st.info("No se encontró assets/test_sample.csv. Regenera los assets.")
        return

    output_key = st.selectbox(
        "Criterio",
        options=specs.output_keys,
        format_func=lambda key: specs.get_output(key).label,
        key="model_output",
    )
    parity_col, residual_col = st.columns([1.0, 1.0], gap="large")
    with parity_col:
        st.plotly_chart(
            _parity_figure(sample, specs, output_key),
            width="stretch",
            config={"displayModeBar": False},
        )
    with residual_col:
        st.plotly_chart(
            _residual_figure(sample, specs, output_key),
            width="stretch",
            config={"displayModeBar": False},
        )

    true = sample[f"true_{output_key}"].to_numpy()
    pred = sample[f"pred_{output_key}"].to_numpy()
    mae = float(np.mean(np.abs(true - pred)))
    bias = float(np.mean(pred - true))
    st.caption(
        f"Muestra de {len(sample):,} lotes · MAE {fmt(mae, 3)} · sesgo medio "
        f"{fmt(bias, 3)} · correlación {np.corrcoef(true, pred)[0, 1]:.3f}."
        .replace(",", ".")
    )

    with st.expander("Qué significa cada métrica y qué no promete el modelo"):
        st.markdown(
            """
- **R²**: proporción de la variación real explicada. No mide si el lote se aprueba.
- **MAE**: error absoluto medio en las unidades del criterio.
- **% en spec**: porcentaje de predicciones dentro de la banda de ficha.
- **Dispersión**: variación entre árboles + residual de test. No es un intervalo de
  confianza formal ni una garantía de conformidad.
- **Datos sintéticos**: el modelo reproduce el generador documentado, no la planta real.
  Para producción, reemplaza el dataset, reentrena y congela la versión.
            """
        )
