"""Componentes de interfaz y estilos de OptiRosquilla."""

from __future__ import annotations

import html
import textwrap
from typing import Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.formatting import fmt, status_meta, verdict_meta
from core.predict import PredictionResult
from core.specs import STATUS_OK, SpecSet, VariableSpec


def apply_style() -> None:
    st.markdown(
        textwrap.dedent(
            """
        <style>
        :root {
            --orp-ink: #111827;
            --orp-muted: #6b7280;
            --orp-line: #e5e7eb;
            --orp-bg: #f8fafc;
            --orp-accent: #0f766e;
        }
        .stApp { background: var(--orp-bg); }
        .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1250px; }
        [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--orp-line); }
        [data-testid="stSidebar"] .block-container { padding-top: 1rem; }
        h1, h2, h3 { letter-spacing: -0.015em; color: var(--orp-ink); }
        .orp-eyebrow {
            font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
            color: var(--orp-muted); font-weight: 600;
        }
        .orp-subtitle { color: var(--orp-muted); font-size: 0.95rem; margin: 0.15rem 0 1.1rem 0; }
        .orp-card {
            background: #ffffff; border: 1px solid var(--orp-line); border-left: 5px solid var(--orp-line);
            border-radius: 12px; padding: 14px 16px 12px 16px; min-height: 158px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .orp-card .label { font-size: 0.72rem; letter-spacing: 0.06em; text-transform: uppercase;
            color: var(--orp-muted); font-weight: 600; line-height: 1.25; min-height: 2.2em; }
        .orp-card .value { font-size: 1.9rem; font-weight: 700; color: var(--orp-ink);
            font-variant-numeric: tabular-nums; line-height: 1.1; margin-top: 2px; }
        .orp-card .unit { font-size: 0.8rem; font-weight: 500; color: var(--orp-muted); }
        .orp-card .status { font-size: 0.74rem; font-weight: 700; letter-spacing: 0.02em; margin-top: 4px; }
        .orp-card .band { display: flex; justify-content: space-between; font-size: 0.66rem;
            color: var(--orp-muted); margin-top: 4px; font-variant-numeric: tabular-nums; }
        .orp-verdict { border-radius: 14px; padding: 18px 22px; margin: 0.4rem 0 1.2rem 0;
            border: 1px solid; border-left-width: 9px; }
        .orp-verdict .head { font-size: 1.25rem; font-weight: 800; letter-spacing: -0.01em; }
        .orp-verdict .sub { font-size: 0.88rem; margin-top: 4px; opacity: 0.9; }
        .orp-chip { display: inline-block; border-radius: 999px; padding: 2px 9px;
            font-size: 0.72rem; font-weight: 700; border: 1px solid; }
        .orp-section { margin-top: 1.6rem; margin-bottom: 0.35rem; font-size: 1.02rem;
            font-weight: 700; color: var(--orp-ink); }
        .orp-note { font-size: 0.78rem; color: var(--orp-muted); }
        .orp-footer { font-size: 0.72rem; color: #94a3b8; line-height: 1.45; }
        div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--orp-line);
            border-radius: 12px; padding: 12px 14px; }
        .stButton > button, .stDownloadButton > button { border-radius: 9px; font-weight: 600; }
        </style>
        """
        ),
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, section: str = "") -> None:
    eyebrow = "OptiRosquilla Pro" + (f" · {section}" if section else "")
    st.markdown(
        f'<div class="orp-eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1 style="margin:0.15rem 0 0 0;font-size:1.9rem">{html.escape(title)}</h1>'
        f'<div class="orp-subtitle">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def section_title(title: str, note: str = "") -> None:
    st.markdown(f'<div class="orp-section">{html.escape(title)}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="orp-note">{html.escape(note)}</div>', unsafe_allow_html=True)


def status_chip(status: str) -> str:
    meta = status_meta(status)
    return (
        f'<span class="orp-chip" style="color:{meta["color"]};background:{meta["bg"]};'
        f'border-color:{meta["border"]}">{meta["icon"]} {meta["label"]}</span>'
    )


def kpi_card(result, output) -> str:
    spec: VariableSpec = output.spec
    meta = status_meta(output.status)
    position = max(0.0, min(1.0, spec.normalized_position(output.value))) * 100
    target_position = max(0.0, min(1.0, spec.normalized_position(spec.target))) * 100
    low = spec.lsl if spec.lsl is not None else 0.0
    high = spec.usl if spec.usl is not None else max(spec.target * 1.5, output.value * 1.1)
    return textwrap.dedent(
        f"""
    <div class="orp-card" style="border-left-color:{meta['color']}">
      <div class="label">{html.escape(spec.label)}</div>
      <div class="value">{fmt(output.value, spec.decimals)}
        <span class="unit">{html.escape(spec.unit)}</span></div>
      <div class="status" style="color:{meta['color']}">{meta['icon']} {meta['label']}</div>
      <div style="position:relative;height:8px;background:#eef2f7;border-radius:999px;margin-top:12px">
        <div style="position:absolute;left:{position:.1f}%;top:-3px;width:3px;height:14px;
                    background:{meta['color']};border-radius:2px"></div>
        <div style="position:absolute;left:{target_position:.1f}%;top:0;bottom:0;width:1px;
                    background:#94a3b8"></div>
      </div>
      <div class="band"><span>{fmt(low, spec.decimals)}</span>
        <span>objetivo {fmt(spec.target, spec.decimals)}</span>
        <span>{fmt(high, spec.decimals)}</span></div>
      <div class="band" style="margin-top:2px"><span>±{fmt(output.sd, spec.decimals)} dispersión</span></div>
    </div>
    """
    ).strip()


def verdict_banner(result: PredictionResult) -> None:
    meta = verdict_meta(result.verdict)
    ok_count = sum(1 for output in result.outputs if output.status == STATUS_OK)
    if result.verdict == "APROBADO":
        detail = "Los cuatro criterios de calidad están dentro de especificación."
    elif result.verdict == "EN LÍMITE":
        detail = "Los criterios cumplen, pero al menos uno está a menos del 5 % de un límite."
    else:
        detail = "Uno o más criterios salen de la ventana de especificación. Revisa las causas."
    causes_html = ""
    if result.causes:
        items = "".join(
            f'<div style="font-size:0.8rem;margin-top:3px">• {html.escape(cause)}</div>'
            for cause in result.causes[:4]
        )
        causes_html = f'<div style="margin-top:8px">{items}</div>'
    # Se emite en una sola línea: un salto con solo espacios parte el bloque HTML en
    # Markdown y hace que el resto se muestre como texto literal.
    banner = (
        f'<div class="orp-verdict" style="background:{meta["bg"]};border-color:{meta["border"]};'
        f'border-left-color:{meta["accent"]};color:{meta["color"]}">'
        '<div style="display:flex;justify-content:space-between;gap:14px;align-items:flex-start">'
        "<div>"
        f'<div class="head">{meta["icon"]} DICTAMEN: {meta["headline"]}</div>'
        f'<div class="sub">{html.escape(detail)}</div>'
        f"{causes_html}"
        "</div>"
        '<div style="text-align:right;min-width:92px">'
        f'<div style="font-size:1.55rem;font-weight:800">{ok_count}/{len(result.outputs)}</div>'
        '<div style="font-size:0.7rem;letter-spacing:0.08em;text-transform:uppercase">criterios OK</div>'
        "</div>"
        "</div>"
        "</div>"
    )
    st.markdown(banner, unsafe_allow_html=True)


def output_cards(result: PredictionResult) -> None:
    columns = st.columns(len(result.outputs))
    for column, output in zip(columns, result.outputs):
        with column:
            st.markdown(kpi_card(result, output), unsafe_allow_html=True)


def spec_table(specs: SpecSet) -> pd.DataFrame:
    rows = []
    for spec in specs.inputs + specs.outputs:
        rows.append(
            {
                "variable": spec.label,
                "unidad": spec.unit,
                "objetivo": spec.target,
                "mínimo": spec.lsl,
                "máximo": spec.usl,
                "dominio": (
                    f"{spec.domain_min:g} – {spec.domain_max:g}"
                    if spec.domain_min is not None and spec.domain_max is not None
                    else "—"
                ),
            }
        )
    return pd.DataFrame(rows)


def output_detail_frame(result: PredictionResult) -> pd.DataFrame:
    rows = []
    for output in result.outputs:
        spec = output.spec
        rows.append(
            {
                "Criterio": spec.label,
                "Valor": round(output.value, spec.decimals),
                "Unidad": spec.unit,
                "Objetivo": spec.target,
                "Mínimo": spec.lsl,
                "Máximo": spec.usl,
                "± Dispersión": round(output.sd, spec.decimals),
                "Estado": status_meta(output.status)["label"],
            }
        )
    return pd.DataFrame(rows)


def style_figure(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=12, t=42, b=12),
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial", size=12, color="#374151"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(gridcolor="#eef2f7", zeroline=False)
    fig.update_yaxes(gridcolor="#eef2f7", zeroline=False)
    return fig


def source_note(text: str) -> None:
    st.markdown(f'<div class="orp-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def key_value_table(rows: Iterable[tuple[str, str]]) -> None:
    body = "".join(
        f"<tr><td style='color:#6b7280;padding:5px 10px 5px 0;white-space:nowrap'>{html.escape(k)}</td>"
        f"<td style='padding:5px 0;font-variant-numeric:tabular-nums'>{html.escape(v)}</td></tr>"
        for k, v in rows
    )
    st.markdown(f"<table style='font-size:0.82rem'>{body}</table>", unsafe_allow_html=True)
