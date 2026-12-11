"""Carga y validación de assets (modelo, especificaciones y metadatos).

Si el ``model.joblib`` publicado no se puede deserializar —típicamente porque el
servidor tiene una versión de scikit-learn distinta a la que creó el pickle— la
app **reconstruye el modelo en memoria** con el dataset versionado, la misma
semilla y los mismos hiperparámetros (``core.model.train_hybrid``). Así el
despliegue nunca se rompe por una incompatibilidad de pickle.
"""

from __future__ import annotations

import json
import logging
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from core.config import DATASET_PATH, METADATA_PATH, MODEL_PATH, MODEL_SEED, SPECS_PATH
from core.model import regression_metrics, target_prediction, train_hybrid
from core.specs import SpecSet

log = logging.getLogger(__name__)


class AssetError(RuntimeError):
    """Error de carga o de contrato entre assets."""


@dataclass
class Assets:
    model: Any
    specs: SpecSet
    metadata: dict
    model_rebuilt: bool = False
    rebuild_reason: str = ""

    def validate(self) -> list[str]:
        errors: list[str] = []
        errors.extend(self.specs.validate())

        n_features = getattr(self.model, "n_features_in_", None)
        if n_features is not None and n_features != len(self.specs.inputs):
            errors.append(
                f"El modelo espera {n_features} entradas y las especificaciones definen "
                f"{len(self.specs.inputs)}."
            )

        n_outputs = getattr(self.model, "n_outputs_", None)
        if n_outputs is not None and n_outputs != len(self.specs.outputs):
            errors.append(
                f"El modelo devuelve {n_outputs} salidas y las especificaciones definen "
                f"{len(self.specs.outputs)}."
            )

        model_features = list(getattr(self.model, "feature_names", []))
        if model_features and model_features != self.specs.input_keys:
            errors.append("El orden de las variables del modelo no coincide con specs.json.")

        meta_features = list(self.metadata.get("features", []))
        if meta_features and meta_features != self.specs.input_keys:
            errors.append("El orden de features de metadata.json no coincide con specs.json.")

        meta_targets = list(self.metadata.get("targets", []))
        if meta_targets and meta_targets != self.specs.output_keys:
            errors.append("Las salidas de metadata.json no coinciden con specs.json.")

        for key in self.specs.output_keys:
            if key not in self.metadata.get("metrics", {}):
                errors.append(f"Falta la métrica de test para «{key}».")

        residual_sd = getattr(self.model, "residual_sd_", None)
        if residual_sd is not None and len(residual_sd) != len(self.specs.outputs):
            errors.append("La dispersión residual del modelo no coincide con las salidas.")

        return errors


def load_model(path: str | Path = MODEL_PATH) -> Any:
    path = Path(path)
    if not path.exists():
        raise AssetError(
            f"No se encontró el modelo en «{path}». Ejecuta: python scripts/build_assets.py"
        )
    try:
        return joblib.load(path)
    except Exception as exc:  # pragma: no cover - depende del entorno
        raise AssetError(
            f"No se pudo cargar el modelo «{path}». Revisa la versión de scikit-learn "
            f"(requirements.txt) y regenera los assets. Detalle: {exc}"
        ) from exc


def load_metadata(path: str | Path = METADATA_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise AssetError(
            f"No se encontraron los metadatos en «{path}». "
            "Ejecuta: python scripts/build_assets.py"
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_specs(path: str | Path = SPECS_PATH) -> SpecSet:
    path = Path(path)
    if not path.exists():
        raise AssetError(
            f"No se encontraron las especificaciones en «{path}». "
            "Ejecuta: python scripts/build_assets.py"
        )
    try:
        return SpecSet.load(path)
    except Exception as exc:
        raise AssetError(f"Especificaciones inválidas en «{path}»: {exc}") from exc


def rebuild_model(
    specs: SpecSet,
    dataset_path: str | Path = DATASET_PATH,
    seed: int = MODEL_SEED,
):
    """Reentrena el modelo desde el dataset versionado (mismo seed e hiperparámetros).

    Devuelve ``(modelo, entrenado)``; no escribe nada en disco, así que funciona en
    sistemas de archivos de solo lectura como los de Streamlit Cloud.
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise AssetError(
            f"No se puede reconstruir el modelo: falta el dataset «{dataset_path}»."
        )
    frame = pd.read_csv(dataset_path)
    missing = [
        key for key in specs.input_keys + specs.output_keys if key not in frame.columns
    ]
    if missing:
        raise AssetError(f"Faltan columnas en el dataset para reconstruir: {missing}")
    trained = train_hybrid(frame, specs, seed=seed)
    return trained.model, trained


def _runtime_metadata(
    metadata: dict, specs: SpecSet, trained, reason: str
) -> dict:
    """Actualiza los metadatos en memoria tras una reconstrucción en tiempo de ejecución."""
    model = trained.model
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        sklearn_version = _pkg_version("scikit-learn")
    except Exception:  # pragma: no cover - sklearn siempre está instalado
        sklearn_version = "?"
    metrics = {
        key: regression_metrics(
            trained.y_test[key].to_numpy(), trained.y_pred[:, i], specs.get_output(key)
        )
        for i, key in enumerate(specs.output_keys)
    }
    updated = dict(metadata)
    updated.update(
        {
            "trained_at": now,
            "sklearn_version": sklearn_version,
            "python_version": platform.python_version(),
            "metrics": metrics,
            "metrics_domain": {},
            "feature_importances": {
                key: round(float(value), 6)
                for key, value in zip(specs.input_keys, model.feature_importances_)
            },
            "predicted_at_target": target_prediction(model, specs),
            "model_hash": "",
            "model_rebuilt": True,
            "model_rebuilt_at": now,
            "model_rebuilt_reason": reason[:500],
        }
    )
    return updated


def load_assets(
    model_path: str | Path = MODEL_PATH,
    specs_path: str | Path = SPECS_PATH,
    metadata_path: str | Path = METADATA_PATH,
    dataset_path: str | Path = DATASET_PATH,
    allow_rebuild: bool = True,
) -> Assets:
    """Carga los assets; si el pickle del modelo no es compatible, lo reconstruye.

    ``allow_rebuild=False`` desactiva la reconstrucción (útil en pruebas).
    """
    specs = load_specs(specs_path)
    metadata = load_metadata(metadata_path)

    rebuilt = False
    reason = ""
    try:
        model = load_model(model_path)
    except AssetError as exc:
        if not allow_rebuild:
            raise
        reason = str(exc)
        log.warning(
            "model.joblib no es legible en este entorno (%s); "
            "reconstruyendo el modelo desde %s",
            exc,
            dataset_path,
        )
        model, trained = rebuild_model(specs, dataset_path)
        metadata = _runtime_metadata(metadata, specs, trained, reason)
        rebuilt = True

    assets = Assets(
        model=model,
        specs=specs,
        metadata=metadata,
        model_rebuilt=rebuilt,
        rebuild_reason=reason,
    )
    errors = assets.validate()
    if errors:
        raise AssetError("Contrato de assets inválido:\n- " + "\n- ".join(errors))
    return assets
