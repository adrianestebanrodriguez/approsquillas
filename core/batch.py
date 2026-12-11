"""Procesamiento masivo de lotes vía CSV."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd

from core.predict import classify_status, predict_matrix, verdict_for_row
from core.specs import SpecSet

MAX_BATCH_ROWS = 5000
TEMPLATE_EXAMPLES = 3


@dataclass
class BatchValidation:
    clean: pd.DataFrame
    errors: pd.DataFrame
    warnings: pd.DataFrame
    n_input: int

    @property
    def n_valid(self) -> int:
        return len(self.clean)

    @property
    def has_errors(self) -> bool:
        return not self.errors.empty


def template_frame(specs: SpecSet) -> pd.DataFrame:
    lows, highs = specs.domain_bounds()
    rows = []
    for index in range(TEMPLATE_EXAMPLES):
        row: dict[str, Any] = {"lote_id": f"L-EJEMPLO-{index + 1}"}
        for spec in specs.inputs:
            if index == 0:
                value = spec.target
            elif index == 1:
                span = (spec.usl - spec.lsl) if (spec.usl is not None and spec.lsl is not None) else 0.0
                value = spec.target + 0.35 * span
            else:
                span = (spec.usl - spec.lsl) if (spec.usl is not None and spec.lsl is not None) else 0.0
                value = spec.target - 0.35 * span
            row[spec.key] = round(float(np.clip(value, lows[spec.key], highs[spec.key])), spec.decimals)
        rows.append(row)
    return pd.DataFrame(rows, columns=["lote_id"] + specs.input_keys)


def template_csv(specs: SpecSet) -> bytes:
    buffer = BytesIO()
    template_frame(specs).to_csv(buffer, index=False, sep=";", encoding="utf-8-sig")
    return buffer.getvalue()


def read_batch_csv(data: Any, specs: SpecSet) -> pd.DataFrame:
    """Lee CSV con separador automático (coma o punto y coma)."""
    for sep in (None, ";", ","):
        data.seek(0)
        try:
            if sep is None:
                frame = pd.read_csv(data, sep=None, engine="python", encoding="utf-8-sig")
            else:
                frame = pd.read_csv(data, sep=sep, encoding="utf-8-sig")
            if frame.shape[1] > 1:
                return frame
        except Exception:
            continue
    raise ValueError("No se pudo leer el CSV. Usa la plantilla descargable.")


def validate_batch(frame: pd.DataFrame, specs: SpecSet) -> BatchValidation:
    errors: list[dict] = []
    warnings: list[dict] = []

    if len(frame) == 0:
        errors.append({"fila": "—", "columna": "—", "mensaje": "El archivo no contiene filas."})
    if len(frame) > MAX_BATCH_ROWS:
        errors.append(
            {
                "fila": "—",
                "columna": "—",
                "mensaje": f"Máximo {MAX_BATCH_ROWS:,} lotes por archivo; llegaron {len(frame):,}.",
            }
        )

    frame = frame.rename(columns=lambda value: str(value).strip())
    missing = [key for key in specs.input_keys if key not in frame.columns]
    for key in missing:
        errors.append(
            {"fila": "—", "columna": key, "mensaje": "Falta la columna obligatoria."}
        )
    if missing:
        return BatchValidation(
            clean=frame.iloc[0:0].copy(), errors=pd.DataFrame(errors), warnings=pd.DataFrame(), n_input=len(frame)
        )

    clean = frame.copy()
    if "lote_id" not in clean.columns:
        clean["lote_id"] = [f"L-{index:05d}" for index in range(1, len(clean) + 1)]
    clean["lote_id"] = clean["lote_id"].astype(str).str.strip()

    invalid_rows: set[int] = set()
    lows, highs = specs.domain_bounds()

    for spec in specs.inputs:
        key = spec.key
        numeric = pd.to_numeric(clean[key], errors="coerce")
        for index in np.where(numeric.isna())[0]:
            original = clean.at[clean.index[index], key]
            message = (
                "Valor vacío o no numérico."
                if pd.isna(original) or str(original).strip() == ""
                else f"Valor no numérico: «{original}»."
            )
            errors.append({"fila": int(index) + 1, "columna": key, "mensaje": message})
            invalid_rows.add(int(index))
        domain_mask = (numeric < lows[key]) | (numeric > highs[key])
        for index in np.where(domain_mask.to_numpy())[0]:
            errors.append(
                {
                    "fila": int(index) + 1,
                    "columna": key,
                    "mensaje": (
                        f"Fuera del dominio del modelo [{lows[key]:g}, {highs[key]:g}]: "
                        f"{numeric.iloc[index]:g}."
                    ),
                }
            )
            invalid_rows.add(int(index))
        if spec.lsl is not None:
            for index in np.where((numeric < spec.lsl).to_numpy())[0]:
                warnings.append(
                    {
                        "fila": int(index) + 1,
                        "columna": key,
                        "mensaje": f"Por debajo del LSL de ficha ({spec.lsl:g}).",
                    }
                )
        if spec.usl is not None:
            for index in np.where((numeric > spec.usl).to_numpy())[0]:
                warnings.append(
                    {
                        "fila": int(index) + 1,
                        "columna": key,
                        "mensaje": f"Por encima del USL de ficha ({spec.usl:g}).",
                    }
                )

    duplicated = clean["lote_id"].duplicated(keep=False)
    if duplicated.any():
        for lote in clean.loc[duplicated, "lote_id"].unique():
            warnings.append(
                {"fila": "—", "columna": "lote_id", "mensaje": f"ID de lote duplicado: «{lote}»."}
            )

    if invalid_rows:
        clean = clean.drop(clean.index[list(invalid_rows)]).reset_index(drop=True)

    return BatchValidation(
        clean=clean,
        errors=pd.DataFrame(errors, columns=["fila", "columna", "mensaje"]),
        warnings=pd.DataFrame(warnings, columns=["fila", "columna", "mensaje"]),
        n_input=len(frame),
    )


def predict_batch(model, specs: SpecSet, frame: pd.DataFrame) -> pd.DataFrame:
    predictions, dispersion = predict_matrix(model, specs, frame, with_uncertainty=True)
    if dispersion is None:
        dispersion = np.zeros_like(predictions)

    results = pd.DataFrame({"lote_id": frame["lote_id"].to_numpy()})
    for spec in specs.inputs:
        results[spec.key] = frame[spec.key].to_numpy()

    for index, spec in enumerate(specs.outputs):
        results[spec.key] = np.round(predictions[:, index], 6)
        results[f"sd_{spec.key}"] = np.round(dispersion[:, index], 6)

    for index, spec in enumerate(specs.outputs):
        results[f"estado_{spec.key}"] = [
            classify_status(spec, value) for value in predictions[:, index]
        ]

    verdicts = [verdict_for_row(specs, row) for row in predictions]
    results["dictamen"] = [item[0] for item in verdicts]
    results["causas"] = [" · ".join(item[1]) if item[1] else "Sin desviaciones" for item in verdicts]
    return results


def summary_frame(results: pd.DataFrame, specs: SpecSet) -> pd.DataFrame:
    total = len(results)
    rows: list[dict] = [{"concepto": "Lotes procesados", "valor": total, "porcentaje": 100.0}]
    for verdict in ("APROBADO", "EN LÍMITE", "RECHAZADO"):
        count = int((results["dictamen"] == verdict).sum())
        rows.append(
            {
                "concepto": verdict.capitalize(),
                "valor": count,
                "porcentaje": round(count / total * 100, 1) if total else 0.0,
            }
        )
    for spec in specs.outputs:
        if spec.key not in results.columns:
            continue
        values = results[spec.key]
        if spec.lsl is None:
            inside = values <= spec.usl
        else:
            inside = values.between(spec.lsl, spec.usl)
        rows.append(
            {
                "concepto": f"Media {spec.label}",
                "valor": round(float(values.mean()), spec.decimals),
                "porcentaje": round(float(inside.mean()) * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def top_causes(results: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for causes in results["causas"]:
        if causes and causes != "Sin desviaciones":
            for cause in str(causes).split(" · "):
                counter[cause] += 1
    if not counter:
        return pd.DataFrame(columns=["causa", "lotes"])
    rows = [{"causa": cause, "lotes": count} for cause, count in counter.most_common(top)]
    return pd.DataFrame(rows)


def _autosize(worksheet) -> None:
    for column_cells in worksheet.columns:
        length = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
        worksheet.column_dimensions[column_cells[0].column_letter].width = min(max(12, length + 2), 42)


def to_excel_bytes(results: pd.DataFrame, summary: pd.DataFrame, specs: SpecSet) -> bytes:
    buffer = BytesIO()
    spec_rows = [
        {
            "tipo": "entrada",
            "variable": spec.key,
            "etiqueta": spec.label,
            "unidad": spec.unit,
            "target": spec.target,
            "lsl": spec.lsl,
            "usl": spec.usl,
        }
        for spec in specs.inputs
    ] + [
        {
            "tipo": "salida",
            "variable": spec.key,
            "etiqueta": spec.label,
            "unidad": spec.unit,
            "target": spec.target,
            "lsl": spec.lsl,
            "usl": spec.usl,
        }
        for spec in specs.outputs
    ]

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Lotes", index=False)
        summary.to_excel(writer, sheet_name="Resumen", index=False)
        pd.DataFrame(spec_rows).to_excel(writer, sheet_name="Especificaciones", index=False)
        for name, worksheet in writer.sheets.items():
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            _autosize(worksheet)
    return buffer.getvalue()
