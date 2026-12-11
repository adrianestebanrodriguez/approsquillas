"""Rutas y constantes del proyecto."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"

MODEL_PATH = ASSETS_DIR / "model.joblib"
SPECS_PATH = ASSETS_DIR / "specs.json"
METADATA_PATH = ASSETS_DIR / "metadata.json"
TEST_SAMPLE_PATH = ASSETS_DIR / "test_sample.csv"
DATASET_PATH = DATA_DIR / "rosquillas_sintetico.csv"

APP_NAME = "OptiRosquilla Pro"
APP_VERSION = "2.0.0"

# Entrenamiento reproducible: misma semilla y mismos hiperparámetros en el build y
# en la reconstrucción de emergencia que hace la app si el .joblib no es legible.
MODEL_SEED = 20261211
MODEL_PARAMS = {
    "linear": {"fit_intercept": True},
    "forest": {
        "n_estimators": 100,
        "max_depth": 18,
        "min_samples_leaf": 10,
        "max_features": 0.8,
        "n_jobs": -1,
        "random_state": MODEL_SEED,
    },
    "linear_weight": 0.7,
}

# En un despliegue multiusuario el archivo de ficha es compartido y efímero:
# se desactiva su edición con ORP_ALLOW_SPEC_EDIT=0.
ALLOW_SPEC_EDIT = os.environ.get("ORP_ALLOW_SPEC_EDIT", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
DISCLAIMER = (
    "Modelo entrenado con datos sintéticos calibrados para desarrollo y docencia. "
    "No sustituye validación experimental, microbiológica ni sensorial."
)
