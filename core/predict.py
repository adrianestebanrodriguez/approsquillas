"""Predicción, clasificación de estado y dictamen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from core.specs import (
    STATUS_OK,
    STATUS_OUT,
    STATUS_WARN,
    WARN_FRACTION,
    SpecSet,
    VariableSpec,
)

VERDICT_APPROVED = "APROBADO"
VERDICT_WARNING = "EN LÍMITE"
VERDICT_REJECTED = "RECHAZADO"


@dataclass(frozen=True)
class OutputResult:
    spec: VariableSpec
    value: float
    sd: float = 0.0
    status: str = STATUS_OK
    margin: float = 1.0

    @property
    def key(self) -> str:
        return self.spec.key

    @property
    def label(self) -> str:
        return self.spec.label

    @property
    def unit(self) -> str:
        return self.spec.unit

    @property
    def target_distance(self) -> float:
        return abs(self.value - self.spec.target) / self.spec.span


@dataclass(frozen=True)
class PredictionResult:
    outputs: tuple[OutputResult, ...]
    verdict: str
    causes: tuple[str, ...] = ()
    input_warnings: tuple[str, ...] = ()

    def by_key(self) -> dict[str, OutputResult]:
        return {item.key: item for item in self.outputs}

    def get(self, key: str) -> OutputResult:
        for item in self.outputs:
            if item.key == key:
                return item
        raise KeyError(key)

    @property
    def approved(self) -> bool:
        return self.verdict == VERDICT_APPROVED

    @property
    def rejected(self) -> bool:
        return self.verdict == VERDICT_REJECTED


def classify_status(spec: VariableSpec, value: float) -> str:
    """ok / warn / out según la banda de especificación y el margen de aviso."""
    tolerance = WARN_FRACTION * spec.span
    if spec.lsl is not None and value < spec.lsl:
        return STATUS_OUT
    if spec.usl is not None and value > spec.usl:
        return STATUS_OUT
    if spec.lsl is not None and value < spec.lsl + tolerance:
        return STATUS_WARN
    if spec.usl is not None and value > spec.usl - tolerance:
        return STATUS_WARN
    return STATUS_OK


def _cause_message(spec: VariableSpec, value: float, status: str) -> str:
    formatted = f"{value:.{spec.decimals}f}".replace(".", ",")
    unit = f" {spec.unit}" if spec.unit else ""
    if status == STATUS_OUT:
        if spec.lsl is not None and value < spec.lsl:
            return (
                f"{spec.label}: {formatted}{unit} por debajo del mínimo "
                f"({spec.lsl:.{spec.decimals}f})"
            )
        return (
            f"{spec.label}: {formatted}{unit} por encima del máximo "
            f"({spec.usl:.{spec.decimals}f})"
        )
    return f"{spec.label}: {formatted}{unit} cerca del límite de especificación"


def _verdict_from_statuses(statuses: Iterable[str]) -> str:
    statuses = list(statuses)
    if STATUS_OUT in statuses:
        return VERDICT_REJECTED
    if STATUS_WARN in statuses:
        return VERDICT_WARNING
    return VERDICT_APPROVED


def predict_formulation(
    model,
    specs: SpecSet,
    values: Mapping[str, float],
    with_uncertainty: bool = True,
) -> PredictionResult:
    errors, warnings = specs.validate_input_values(values, strict_domain=True)
    if errors:
        raise ValueError("Entradas inválidas:\n- " + "\n- ".join(errors))

    ordered = specs.coerce_inputs(values)
    frame = pd.DataFrame([ordered], columns=specs.input_keys)

    if with_uncertainty and hasattr(model, "predict_with_dispersion"):
        mean, dispersion = model.predict_with_dispersion(frame)
        mean_row = np.asarray(mean)[0]
        sd_row = np.asarray(dispersion)[0]
    else:
        mean_row = np.asarray(model.predict(frame))[0]
        sd_row = np.zeros_like(mean_row)

    outputs: list[OutputResult] = []
    causes: list[str] = []
    for index, spec in enumerate(specs.outputs):
        value = float(mean_row[index])
        sd = float(sd_row[index])
        status = classify_status(spec, value)
        outputs.append(
            OutputResult(
                spec=spec,
                value=value,
                sd=sd,
                status=status,
                margin=spec.normalized_margin(value),
            )
        )
        if status != STATUS_OK:
            causes.append(_cause_message(spec, value, status))

    verdict = _verdict_from_statuses(output.status for output in outputs)
    return PredictionResult(
        outputs=tuple(outputs),
        verdict=verdict,
        causes=tuple(causes),
        input_warnings=tuple(warnings),
    )


def predict_matrix(
    model,
    specs: SpecSet,
    frame: pd.DataFrame,
    with_uncertainty: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predicción vectorizada. Devuelve (media, dispersión|None)."""
    missing = [key for key in specs.input_keys if key not in frame.columns]
    if missing:
        raise ValueError(f"Faltan columnas para predecir: {missing}")
    ordered = frame[specs.input_keys]
    if with_uncertainty and hasattr(model, "predict_with_dispersion"):
        mean, dispersion = model.predict_with_dispersion(ordered)
        return np.asarray(mean), np.asarray(dispersion)
    mean = np.asarray(model.predict(ordered))
    if mean.ndim == 1:
        mean = mean.reshape(-1, 1)
    return mean, None


def verdict_for_row(specs: SpecSet, predictions: Sequence[float]) -> tuple[str, list[str]]:
    statuses = [classify_status(spec, value) for spec, value in zip(specs.outputs, predictions)]
    causes = [
        _cause_message(spec, value, status)
        for spec, value, status in zip(specs.outputs, predictions, statuses)
        if status != STATUS_OK
    ]
    return _verdict_from_statuses(statuses), causes


def result_rows(result: PredictionResult) -> list[dict]:
    rows = []
    for output in result.outputs:
        rows.append(
            {
                "salida": output.label,
                "valor": round(output.value, output.spec.decimals),
                "unidad": output.unit,
                "objetivo": output.spec.target,
                "minimo": output.spec.lsl,
                "maximo": output.spec.usl,
                "estado": output.status,
                "margen": round(output.margin, 3),
            }
        )
    return rows


def target_distance_rows(result: PredictionResult) -> list[dict]:
    return [
        {
            "salida": output.label,
            "desviacion": round(output.target_distance * 100, 1),
            "estado": output.status,
        }
        for output in result.outputs
    ]
