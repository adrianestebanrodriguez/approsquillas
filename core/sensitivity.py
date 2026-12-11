"""Análisis de sensibilidad: tornado, barridos y superficies."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from core.predict import predict_matrix
from core.specs import SpecSet


def _base_frame(specs: SpecSet, base: Mapping[str, float]) -> pd.DataFrame:
    values = {key: float(base[key]) for key in specs.input_keys}
    return pd.DataFrame([values], columns=specs.input_keys)


def tornado_data(
    model,
    specs: SpecSet,
    base: Mapping[str, float],
    output_key: str,
    pct: float = 0.10,
) -> pd.DataFrame:
    """Efecto de mover cada entrada ±pct de su dominio, con el resto fijo."""
    output_index = specs.output_keys.index(output_key)
    rows = []
    for spec in specs.inputs:
        low = spec.domain_min if spec.domain_min is not None else spec.target * 0.5
        high = spec.domain_max if spec.domain_max is not None else spec.target * 1.5
        delta = pct * (high - low)
        down = max(low, float(base[spec.key]) - delta)
        up = min(high, float(base[spec.key]) + delta)
        frame = pd.DataFrame(
            [
                {**{key: float(base[key]) for key in specs.input_keys}, spec.key: down},
                {**{key: float(base[key]) for key in specs.input_keys}, spec.key: up},
            ],
            columns=specs.input_keys,
        )
        predictions, _ = predict_matrix(model, specs, frame)
        low_out = float(predictions[0, output_index])
        high_out = float(predictions[1, output_index])
        rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "down_value": down,
                "up_value": up,
                "down_output": low_out,
                "up_output": high_out,
                "delta": high_out - low_out,
                "impact": abs(high_out - low_out),
            }
        )
    return pd.DataFrame(rows).sort_values("impact", ascending=False).reset_index(drop=True)


def sweep_1d(
    model,
    specs: SpecSet,
    base: Mapping[str, float],
    input_key: str,
    output_key: str,
    n: int = 60,
) -> pd.DataFrame:
    spec = specs.get_input(input_key)
    output_index = specs.output_keys.index(output_key)
    low = spec.domain_min if spec.domain_min is not None else spec.target * 0.5
    high = spec.domain_max if spec.domain_max is not None else spec.target * 1.5
    grid = np.linspace(low, high, n)
    frame = pd.DataFrame(
        [
            {**{key: float(base[key]) for key in specs.input_keys}, input_key: value}
            for value in grid
        ],
        columns=specs.input_keys,
    )
    predictions, _ = predict_matrix(model, specs, frame)
    return pd.DataFrame({"x": grid, "y": predictions[:, output_index]})


def surface_2d(
    model,
    specs: SpecSet,
    base: Mapping[str, float],
    x_key: str,
    y_key: str,
    output_key: str,
    n: int = 36,
) -> dict:
    x_spec = specs.get_input(x_key)
    y_spec = specs.get_input(y_key)
    x_low = x_spec.domain_min if x_spec.domain_min is not None else x_spec.target * 0.5
    x_high = x_spec.domain_max if x_spec.domain_max is not None else x_spec.target * 1.5
    y_low = y_spec.domain_min if y_spec.domain_min is not None else y_spec.target * 0.5
    y_high = y_spec.domain_max if y_spec.domain_max is not None else y_spec.target * 1.5
    x_values = np.linspace(x_low, x_high, n)
    y_values = np.linspace(y_low, y_high, n)
    xx, yy = np.meshgrid(x_values, y_values)
    frame = pd.DataFrame(
        {
            **{key: np.full(n * n, float(base[key])) for key in specs.input_keys},
            x_key: xx.ravel(),
            y_key: yy.ravel(),
        },
        columns=specs.input_keys,
    )
    output_index = specs.output_keys.index(output_key)
    predictions, _ = predict_matrix(model, specs, frame)
    z = predictions[:, output_index].reshape(n, n)
    return {"x": x_values, "y": y_values, "z": z}


def local_drivers(
    model,
    specs: SpecSet,
    base: Mapping[str, float],
    output_key: str,
    pct: float = 0.10,
    top: int = 3,
) -> pd.DataFrame:
    data = tornado_data(model, specs, base, output_key, pct=pct)
    return data.head(top)
