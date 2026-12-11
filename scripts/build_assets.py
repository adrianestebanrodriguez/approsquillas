"""Construye los assets de OptiRosquilla: dataset, modelo, especificaciones y metadatos.

Uso:
    python scripts/build_assets.py            # reutiliza el CSV si existe
    python scripts/build_assets.py --force    # regenera dataset y modelo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import (  # noqa: E402
    APP_VERSION,
    ASSETS_DIR,
    DATASET_PATH,
    DISCLAIMER,
    METADATA_PATH,
    MODEL_PARAMS,
    MODEL_PATH,
    SPECS_PATH,
    TEST_SAMPLE_PATH,
)
from core.model import (  # noqa: E402
    regression_metrics,
    target_prediction,
    train_hybrid,
)
from core.specs import SpecSet  # noqa: E402
from data.generate_dataset import SEED, generate  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(force: bool = False, n_samples: int = 15000) -> dict:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(parents=True, exist_ok=True)

    if force or not DATASET_PATH.exists():
        print(f"[1/5] Generando dataset sintético ({n_samples:,} lotes)...")
        frame = generate(n=n_samples, seed=SEED)
        frame.to_csv(DATASET_PATH, index=False, encoding="utf-8")
    else:
        print(f"[1/5] Reutilizando dataset: {DATASET_PATH}")
        frame = pd.read_csv(DATASET_PATH)

    specs = SpecSet.default()
    print("[2/5] Validando dataset y especificaciones...")
    missing = [key for key in specs.input_keys + specs.output_keys if key not in frame.columns]
    if missing:
        raise SystemExit(f"Faltan columnas en el dataset: {missing}")

    print(f"[3/5] Entrenando modelo híbrido ({15000 * 0.8:,.0f} train aprox.)...")
    trained = train_hybrid(frame, specs, seed=SEED)
    model = trained.model
    X_test, Y_test, y_pred = trained.x_test, trained.y_test, trained.y_pred

    metrics = {
        key: regression_metrics(Y_test[key].to_numpy(), y_pred[:, i], specs.get_output(key))
        for i, key in enumerate(specs.output_keys)
    }

    # Desempeño en la caja completa del dominio (colas incluidas).
    rng = np.random.default_rng(SEED + 1)
    lows, highs = specs.domain_bounds()
    domain_frame = pd.DataFrame(
        {key: rng.uniform(lows[key], highs[key], 4000) for key in specs.input_keys}
    )
    from data.generate_dataset import simulate

    domain_truth = simulate(domain_frame, specs, rng=rng, noise=True)
    domain_pred = model.predict(domain_frame[specs.input_keys])
    metrics_domain = {
        key: regression_metrics(
            domain_truth[key].to_numpy(), domain_pred[:, i], specs.get_output(key)
        )
        for i, key in enumerate(specs.output_keys)
    }

    predicted_at_target = target_prediction(model, specs)

    print("[4/5] Guardando modelo, especificaciones y metadatos...")
    joblib.dump(model, MODEL_PATH, compress=3)
    model_hash = _sha256(MODEL_PATH)
    dataset_hash = _sha256(DATASET_PATH)

    # Muestra de test para paridad y residuales.
    sample_n = min(800, len(X_test))
    sample = X_test.head(sample_n).reset_index(drop=True)
    sample_pred = model.predict(sample)
    for i, key in enumerate(specs.output_keys):
        sample[f"true_{key}"] = Y_test.head(sample_n)[key].to_numpy()
        sample[f"pred_{key}"] = sample_pred[:, i]
    sample.to_csv(TEST_SAMPLE_PATH, index=False, encoding="utf-8")

    specs_payload = specs.to_payload()
    specs_payload["predicted_at_target"] = predicted_at_target
    specs_payload["model_version"] = APP_VERSION
    with open(SPECS_PATH, "w", encoding="utf-8") as handle:
        json.dump(specs_payload, handle, ensure_ascii=False, indent=2)

    importances = {
        key: round(float(value), 6)
        for key, value in zip(specs.input_keys, model.feature_importances_)
    }

    metadata = {
        "app_version": APP_VERSION,
        "model_version": APP_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "seed": SEED,
        "n_samples": int(len(frame)),
        "n_train": int(len(trained.x_train)),
        "n_test": int(len(X_test)),
        "features": specs.input_keys,
        "targets": specs.output_keys,
        "model_params": MODEL_PARAMS,
        "input_ranges": {
            spec.key: {
                "min": spec.domain_min,
                "max": spec.domain_max,
                "target": spec.target,
                "lsl": spec.lsl,
                "usl": spec.usl,
                "unit": spec.unit,
            }
            for spec in specs.inputs
        },
        "feature_importances": importances,
        "metrics": metrics,
        "metrics_domain": metrics_domain,
        "predicted_at_target": predicted_at_target,
        "dataset_hash": dataset_hash,
        "model_hash": model_hash,
        "dataset": {
            "path": str(DATASET_PATH.relative_to(ROOT)),
            "n_samples": int(len(frame)),
            "synthetic": True,
            "generator": "data/generate_dataset.py",
        },
        "disclaimer": DISCLAIMER,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print("[5/5] Verificación de aceptación...")
    errors = specs.validate()
    if errors:
        raise SystemExit("Especificaciones inválidas:\n- " + "\n- ".join(errors))

    failures = []
    for spec in specs.outputs:
        value = predicted_at_target[spec.key]
        if not spec.contains(value):
            failures.append(f"{spec.key}: {value} fuera de [{spec.lsl}, {spec.usl}]")
    if failures:
        raise SystemExit(
            "El modelo no cumple la ficha en el punto de target:\n- " + "\n- ".join(failures)
        )

    for spec in specs.outputs:
        r2 = metrics[spec.key]["r2"]
        if r2 < 0.80:
            failures.append(f"{spec.key}: R²={r2:.3f} < 0.80")
    if failures:
        raise SystemExit("Métricas insuficientes:\n- " + "\n- ".join(failures))

    print("\nModelo y assets listos.")
    print(f"  model.joblib     {MODEL_PATH.stat().st_size / 1e6:.1f} MB")
    print(f"  specs.json       {SPECS_PATH.stat().st_size / 1e3:.1f} kB")
    print(f"  metadata.json    {METADATA_PATH.stat().st_size / 1e3:.1f} kB")
    print("\nPredicción en el target de ficha:")
    for spec in specs.outputs:
        value = predicted_at_target[spec.key]
        status = "OK" if spec.contains(value) else "FUERA"
        print(f"  {spec.key:<24} {value:7.3f} {spec.unit:<8} {status}")
    print("\nMétricas de test:")
    for key, row in metrics.items():
        print(
            f"  {key:<24} R²={row['r2']:.3f}  MAE={row['mae']:.3f}  "
            f"en spec={row['pct_in_spec']:.1f}%"
        )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Construye los assets de OptiRosquilla.")
    parser.add_argument("--force", action="store_true", help="Regenerar dataset y modelo.")
    parser.add_argument("--n", type=int, default=15000, help="Número de lotes sintéticos.")
    args = parser.parse_args(argv)
    build(force=args.force, n_samples=args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
