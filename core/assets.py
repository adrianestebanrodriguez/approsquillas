"""Carga y validación de assets (modelo, especificaciones y metadatos)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from core.config import METADATA_PATH, MODEL_PATH, SPECS_PATH
from core.specs import SpecSet


class AssetError(RuntimeError):
    """Error de carga o de contrato entre assets."""


@dataclass
class Assets:
    model: Any
    specs: SpecSet
    metadata: dict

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


def load_assets(
    model_path: str | Path = MODEL_PATH,
    specs_path: str | Path = SPECS_PATH,
    metadata_path: str | Path = METADATA_PATH,
) -> Assets:
    assets = Assets(
        model=load_model(model_path),
        specs=load_specs(specs_path),
        metadata=load_metadata(metadata_path),
    )
    errors = assets.validate()
    if errors:
        raise AssetError("Contrato de assets inválido:\n- " + "\n- ".join(errors))
    return assets
