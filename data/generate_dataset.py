"""Generador del dataset sintético de proceso para OptiRosquilla.

El modelo reproduce relaciones físicas plausibles del proceso:
  * expansión con óptimo térmico y penalización por queso/amilosa,
  * fracturabilidad por retrogradación de amilosa y sobre-horneado,
  * defecto sensorial asociado a carga microbiológica y humedad,
  * dispersión de tamaño por desviación térmica y exceso de yuca.

Uso:
    python data/generate_dataset.py            # genera data/rosquillas_sintetico.csv
    python -m data.generate_dataset --n 20000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import DATASET_PATH  # noqa: E402
from core.specs import SpecSet  # noqa: E402

SEED = 20261211

# Ruido de proceso por salida (desviación estándar).
NOISE = {
    "expansion_cm3_g": 0.10,
    "fracturabilidad_pct": 0.18,
    "defecto_sensorial": 0.09,
    "cv_tamano_pct": 0.17,
}

PHYSICAL_BOUNDS = {
    "expansion_cm3_g": (2.20, 4.80),
    "fracturabilidad_pct": (0.20, 12.00),
    "defecto_sensorial": (0.00, 10.00),
    "cv_tamano_pct": (1.50, 15.00),
}


def _standardized(frame: pd.DataFrame, specs: SpecSet) -> dict[str, np.ndarray]:
    """z = (x - target) / (rango_ficha / 4)  →  z ≈ ±2 en LSL/USL."""
    z: dict[str, np.ndarray] = {}
    for spec in specs.inputs:
        scale = spec.span / 4.0
        z[spec.key] = (frame[spec.key].to_numpy(dtype=float) - spec.target) / scale
    return z


def _soft(z: np.ndarray, free: float = 1.5) -> np.ndarray:
    """Penalización cuadrática solo fuera de la zona robusta |z| <= free."""
    excess = np.maximum(0.0, np.abs(z) - free)
    return excess**2


def simulate(
    frame: pd.DataFrame,
    specs: SpecSet,
    rng: np.random.Generator | None = None,
    noise: bool = True,
) -> pd.DataFrame:
    """Aplica el modelo de proceso a un DataFrame de entradas."""
    z = _standardized(frame, specs)
    n = len(frame)

    zac = z["acidez_almidon_yuca"]
    zpe = z["poder_expansion_yuca"]
    zam = z["amilosa_maiz_pct"]
    zhum = z["humedad_queso"]
    zmic = z["carga_micro_queso"]
    zrat = z["ratio_yuca_maiz"]
    zque = z["porcentaje_queso"]
    zgra = z["porcentaje_grasa"]
    ztmp = z["temp_horno_c"]
    ztim = z["tiempo_horno_min"]

    expansion = (
        3.58
        + 0.15 * zpe
        + 0.10 * zrat
        - 0.09 * zam
        - 0.10 * zque
        + 0.04 * zgra
        - 0.30 * _soft(zgra)
        + 0.03 * zac
        - 0.30 * _soft(zac)
        + 0.03 * zhum
        - 0.25 * _soft(zhum)
        + 0.10 * ztmp
        - 0.30 * _soft(ztmp - 0.20)
        - 0.03 * ztim
        + 0.02 * ztmp * ztim
    )

    fracturabilidad = (
        1.85
        + 0.42 * zam
        + 0.20 * zrat
        - 0.28 * zpe
        - 0.30 * zgra
        - 0.12 * zque
        + 0.16 * ztmp
        + 0.12 * ztim
        - 0.06 * zgra * zam
        + 0.10 * zac**2
        + 0.12 * np.maximum(0.0, np.abs(zhum) - 1.0)
    )

    defecto = (
        0.50
        + 0.65 * zmic
        + 0.16 * np.abs(zac)
        + 0.14 * zhum
        + 0.10 * ztim
        + 0.06 * ztmp
        - 0.08 * zque
        + 0.05 * zgra
        + 0.08 * zhum * zmic
    )

    cv_tamano = (
        4.05
        + 0.42 * np.abs(ztmp - 0.15)
        + 0.26 * zrat
        - 0.12 * ztim
        - 0.10 * zpe
        + 0.10 * zhum
        + 0.08 * zque
        + 0.08 * np.abs(zgra)
    )

    values = {
        "expansion_cm3_g": expansion,
        "fracturabilidad_pct": fracturabilidad,
        "defecto_sensorial": defecto,
        "cv_tamano_pct": cv_tamano,
    }

    if noise:
        generator = rng or np.random.default_rng(SEED)
        for key, sigma in NOISE.items():
            values[key] = values[key] + generator.normal(0.0, sigma, n)

    for key, (low, high) in PHYSICAL_BOUNDS.items():
        values[key] = np.clip(values[key], low, high)

    out = frame.copy()
    for key, array in values.items():
        out[key] = np.round(array, 4)
    return out


def generate(n: int = 15000, seed: int = SEED, target_fraction: float = 0.40) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    specs = SpecSet.default()
    lows, highs = specs.domain_bounds()

    n_target = int(round(n * target_fraction))
    n_uniform = n - n_target

    uniform = pd.DataFrame(
        {key: rng.uniform(lows[key], highs[key], n_uniform) for key in specs.input_keys}
    )

    normal = pd.DataFrame(
        {
            key: rng.normal(
                specs.get_input(key).target,
                0.20 * (highs[key] - lows[key]),
                n_target,
            )
            for key in specs.input_keys
        }
    )
    for key in specs.input_keys:
        normal[key] = np.clip(normal[key], lows[key], highs[key])

    frame = pd.concat([uniform, normal], ignore_index=True)
    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    frame.insert(0, "lote_id", [f"L-{i:05d}" for i in range(1, len(frame) + 1)])
    frame = simulate(frame, specs, rng=rng, noise=True)
    return frame


def compliance_summary(frame: pd.DataFrame, specs: SpecSet) -> pd.DataFrame:
    rows = []
    for spec in specs.outputs:
        values = frame[spec.key]
        inside = values.notna()
        if spec.lsl is not None:
            inside &= values >= spec.lsl
        if spec.usl is not None:
            inside &= values <= spec.usl
        rows.append(
            {
                "salida": spec.key,
                "media": round(float(values.mean()), 3),
                "sd": round(float(values.std()), 3),
                "min": round(float(values.min()), 3),
                "max": round(float(values.max()), 3),
                "pct_dentro": round(float(inside.mean()) * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera el dataset sintético de rosquillas.")
    parser.add_argument("--n", type=int, default=15000, help="Número de lotes (default 15000).")
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla aleatoria.")
    parser.add_argument("--out", type=Path, default=DATASET_PATH, help="Ruta de salida CSV.")
    args = parser.parse_args(argv)

    frame = generate(n=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False, encoding="utf-8")
    specs = SpecSet.default()

    print(f"Dataset: {args.out}  ({len(frame):,} lotes, {frame.shape[1]} columnas)")
    print(compliance_summary(frame, specs).to_string(index=False))

    # Verificación del punto de ficha (sin ruido).
    target = pd.DataFrame([specs.target_vector()])
    baseline = simulate(target, specs, noise=False)
    print("\nPredicción determinista en el target de ficha:")
    for spec in specs.outputs:
        value = float(baseline[spec.key].iloc[0])
        status = "OK" if spec.contains(value) else "FUERA"
        print(f"  {spec.key:<24} {value:7.3f} {spec.unit:<8} {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
