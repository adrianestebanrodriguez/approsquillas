"""Reporte HTML autocontenido por lote (sin dependencias externas)."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Mapping

from core.config import APP_NAME, APP_VERSION, DISCLAIMER
from core.formatting import fmt, status_meta, verdict_meta
from core.predict import PredictionResult
from core.specs import SpecSet


def _bar(spec, value: float, status: str) -> str:
    position = spec.normalized_position(value) * 100.0
    meta = status_meta(status)
    return (
        '<div style="position:relative;height:10px;background:#e5e7eb;border-radius:999px;'
        'margin-top:10px;overflow:hidden">'
        f'<div style="position:absolute;left:0;top:0;bottom:0;width:{position:.1f}%;'
        f'background:{meta["color"]};opacity:.85"></div>'
        "</div>"
        f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#6b7280;'
        f'margin-top:4px"><span>{fmt(spec.lsl if spec.lsl is not None else 0, spec.decimals)}</span>'
        f'<span>objetivo {fmt(spec.target, spec.decimals)}</span>'
        f'<span>{fmt(spec.usl, spec.decimals)}</span></div>'
    )


def build_report(
    result: PredictionResult,
    specs: SpecSet,
    metadata: Mapping,
    values: Mapping[str, float],
    lote_id: str,
    generated_at: datetime | None = None,
) -> str:
    timestamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    verdict = verdict_meta(result.verdict)
    safe_lote = html.escape(str(lote_id))

    cards = []
    for output in result.outputs:
        spec = output.spec
        meta = status_meta(output.status)
        cards.append(
            f"""
            <div style="border:1px solid #e5e7eb;border-left:5px solid {meta['color']};
                        border-radius:12px;padding:14px 16px;background:#ffffff">
              <div style="font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#6b7280">
                {html.escape(spec.label)}
              </div>
              <div style="font-size:26px;font-weight:700;color:#111827;margin-top:4px">
                {fmt(output.value, spec.decimals)}
                <span style="font-size:12px;font-weight:500;color:#6b7280">{html.escape(spec.unit)}</span>
              </div>
              <div style="font-size:12px;color:{meta['color']};font-weight:600;margin-top:2px">
                {meta['icon']} {meta['label']} · banda {fmt(spec.lsl if spec.lsl is not None else 0, spec.decimals)}–{fmt(spec.usl, spec.decimals)}
              </div>
              {_bar(spec, output.value, output.status)}
            </div>
            """
        )

    output_rows = []
    for output in result.outputs:
        spec = output.spec
        meta = status_meta(output.status)
        output_rows.append(
            f"<tr>"
            f"<td>{html.escape(spec.label)}</td>"
            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>{fmt(output.value, spec.decimals)}</td>"
            f"<td>{html.escape(spec.unit)}</td>"
            f"<td style='text-align:right'>{fmt(spec.target, spec.decimals)}</td>"
            f"<td style='text-align:right'>{fmt(spec.lsl, spec.decimals) if spec.lsl is not None else '—'}</td>"
            f"<td style='text-align:right'>{fmt(spec.usl, spec.decimals)}</td>"
            f"<td style='text-align:right'>±{fmt(output.sd, spec.decimals)}</td>"
            f"<td style='color:{meta['color']};font-weight:600'>{meta['label']}</td>"
            f"</tr>"
        )

    input_rows = []
    for spec in specs.inputs:
        value = float(values[spec.key])
        out = spec.lsl is not None and value < spec.lsl or spec.usl is not None and value > spec.usl
        color = "#b91c1c" if out else "#374151"
        input_rows.append(
            f"<tr>"
            f"<td>{html.escape(spec.label)}</td>"
            f"<td style='text-align:right;color:{color};font-variant-numeric:tabular-nums'>"
            f"{fmt(value, spec.decimals)}</td>"
            f"<td>{html.escape(spec.unit)}</td>"
            f"<td style='text-align:right'>{fmt(spec.target, spec.decimals)}</td>"
            f"<td style='text-align:right'>{fmt(spec.lsl, spec.decimals) if spec.lsl is not None else '—'}</td>"
            f"<td style='text-align:right'>{fmt(spec.usl, spec.decimals)}</td>"
            f"</tr>"
        )

    causes_html = "".join(
        f"<li>{html.escape(cause)}</li>" for cause in result.causes
    ) or "<li>Sin desviaciones: todos los criterios dentro de especificación.</li>"

    warnings_html = ""
    if result.input_warnings:
        items = "".join(f"<li>{html.escape(item)}</li>" for item in result.input_warnings)
        warnings_html = (
            "<div class='note'><strong>Advertencias de entrada</strong><ul>"
            f"{items}</ul></div>"
        )

    model_version = html.escape(str(metadata.get("model_version", "—")))
    sklearn_version = html.escape(str(metadata.get("sklearn_version", "—")))
    dataset_hash = html.escape(str(metadata.get("dataset_hash", "—"))[:16])
    specs_version = html.escape(specs.version)
    verdict_label = verdict["headline"] if result.verdict != "EN LÍMITE" else "LOTE EN LÍMITE"

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reporte de lote {safe_lote} · {APP_NAME}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#f8fafc; color:#111827;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }}
  .page {{ max-width: 980px; margin: 0 auto; padding: 32px 24px 56px; }}
  .header {{ display:flex; justify-content:space-between; gap:16px; align-items:flex-start; }}
  .brand {{ font-size:13px; letter-spacing:.08em; text-transform:uppercase; color:#6b7280; }}
  h1 {{ font-size:26px; margin:4px 0 0; }}
  .meta {{ font-size:12px; color:#6b7280; text-align:right; line-height:1.6; }}
  .verdict {{ margin:22px 0 20px; border:1px solid {verdict['border']}; background:{verdict['bg']};
              border-left:8px solid {verdict['accent']}; border-radius:12px; padding:18px 20px; }}
  .verdict h2 {{ margin:0; font-size:20px; color:{verdict['color']}; }}
  .verdict p {{ margin:6px 0 0; color:{verdict['color']}; font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }}
  h3 {{ font-size:15px; margin:26px 0 10px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid #e5e7eb;
           border-radius:10px; overflow:hidden; font-size:12px; }}
  th {{ background:#f9fafb; color:#6b7280; text-align:left; font-weight:600; padding:9px 10px;
        border-bottom:1px solid #e5e7eb; }}
  td {{ padding:9px 10px; border-bottom:1px solid #f3f4f6; }}
  tr:last-child td {{ border-bottom:none; }}
  .note {{ background:#fffbeb; border:1px solid #fcd34d; border-radius:10px; padding:12px 14px;
           font-size:12px; color:#78350f; margin-top:12px; }}
  .note ul {{ margin:6px 0 0 18px; padding:0; }}
  .disclaimer {{ margin-top:22px; font-size:11px; color:#6b7280; line-height:1.5;
                 border-top:1px solid #e5e7eb; padding-top:12px; }}
  @media print {{ body {{ background:#fff; }} .page {{ padding:0; }} }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <div class="brand">{APP_NAME} · Reporte de calidad</div>
      <h1>Lote {safe_lote}</h1>
    </div>
    <div class="meta">
      Generado: {timestamp}<br>
      Modelo: v{model_version} · sklearn {sklearn_version}<br>
      Especificaciones: v{specs_version}<br>
      Hash dataset: {dataset_hash}
    </div>
  </div>

  <div class="verdict">
    <h2>{verdict['icon']} DICTAMEN: {verdict_label}</h2>
    <p>{'Los cuatro criterios de calidad están dentro de especificación.' if result.verdict == 'APROBADO' else 'Revisa las causas y la tabla de salidas antes de liberar el lote.'}</p>
  </div>

  <div class="grid">
    {''.join(cards)}
  </div>

  <h3>Detalle de salidas</h3>
  <table>
    <thead><tr>
      <th>Criterio</th><th style="text-align:right">Valor</th><th>Unidad</th>
      <th style="text-align:right">Objetivo</th><th style="text-align:right">Mínimo</th>
      <th style="text-align:right">Máximo</th><th style="text-align:right">Dispersión</th><th>Estado</th>
    </tr></thead>
    <tbody>{''.join(output_rows)}</tbody>
  </table>

  <h3>Causas del dictamen</h3>
  <div class="note"><ul>{causes_html}</ul></div>
  {warnings_html}

  <h3>Entradas del lote</h3>
  <table>
    <thead><tr>
      <th>Variable</th><th style="text-align:right">Valor</th><th>Unidad</th>
      <th style="text-align:right">Objetivo</th><th style="text-align:right">Mínimo</th>
      <th style="text-align:right">Máximo</th>
    </tr></thead>
    <tbody>{''.join(input_rows)}</tbody>
  </table>

  <div class="disclaimer">
    <strong>Aviso:</strong> {html.escape(DISCLAIMER)}
    La dispersión mostrada es la desviación entre los árboles del modelo más el residual
    estimado; no es un intervalo de confianza formal ni una garantía de conformidad.
    Generado con {APP_NAME} v{APP_VERSION}.
  </div>
</div>
</body>
</html>"""
