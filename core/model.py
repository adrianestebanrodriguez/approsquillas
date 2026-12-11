"""Modelo híbrido: tendencia lineal + corrección no lineal por bosque.

La parte lineal captura los efectos principales y extrapola de forma estable en los
bordes del dominio; el bosque corrige curvaturas, umbrales e interacciones. La
dispersión entre los árboles del bosque se usa como señal de incertidumbre del modelo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from core.config import MODEL_PARAMS, MODEL_SEED

if TYPE_CHECKING:  # pragma: no cover - solo para anotaciones
    from core.specs import SpecSet


class HybridModel:
    """Modelo multi-salida con API compatible con ``predict`` de scikit-learn."""

    def __init__(
        self,
        linear_model: Any,
        residual_model: Any,
        residual_sd: Sequence[float],
        feature_names: Sequence[str],
        target_names: Sequence[str],
        linear_weight: float = 0.7,
    ) -> None:
        self.linear_model_ = linear_model
        self.residual_model_ = residual_model
        self.residual_sd_ = np.asarray(residual_sd, dtype=float)
        self.feature_names = list(feature_names)
        self.target_names = list(target_names)
        self.linear_weight = float(linear_weight)

    # ------------------------------------------------------------- metadatos
    @property
    def n_features_in_(self) -> int:
        return len(self.feature_names)

    @property
    def n_outputs_(self) -> int:
        return len(self.target_names)

    @property
    def feature_names_in_(self) -> np.ndarray:
        return np.asarray(self.feature_names)

    @property
    def estimators_(self) -> list:
        return list(self.residual_model_.estimators_)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Importancia combinada: contribución lineal media + bosque de residuales."""
        linear = np.asarray(self.linear_model_.coef_, dtype=float)
        linear = np.abs(linear)
        totals = linear.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1.0
        linear_norm = (linear / totals).mean(axis=0)

        forest = np.asarray(self.residual_model_.feature_importances_, dtype=float)
        forest_sum = forest.sum()
        if forest_sum > 0:
            forest = forest / forest_sum
        combined = self.linear_weight * linear_norm + (1.0 - self.linear_weight) * forest
        combined_sum = combined.sum()
        return combined / combined_sum if combined_sum > 0 else combined

    # ------------------------------------------------------------- predicción
    def _as_frame(self, X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [name for name in self.feature_names if name not in X.columns]
            if missing:
                raise ValueError(f"Faltan columnas para predecir: {missing}")
            return X[self.feature_names]
        array = np.asarray(X, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Se esperaban {self.n_features_in_} columnas y llegaron {array.shape[1]}."
            )
        return pd.DataFrame(array, columns=self.feature_names)

    def predict_components(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        frame = self._as_frame(X)
        linear = np.asarray(self.linear_model_.predict(frame), dtype=float)
        residual = np.asarray(self.residual_model_.predict(frame), dtype=float)
        if linear.ndim == 1:
            linear = linear.reshape(-1, 1)
        if residual.ndim == 1:
            residual = residual.reshape(-1, 1)
        return linear, residual

    def predict(self, X: Any) -> np.ndarray:
        linear, residual = self.predict_components(X)
        return linear + residual

    def predict_with_dispersion(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve (media, dispersión) por fila y salida.

        La dispersión combina la desviación entre árboles del bosque de residuales
        con la desviación residual estimada en test. Es una señal de estabilidad,
        no un intervalo de confianza formal.
        """
        frame = self._as_frame(X)
        mean = self.predict(frame)
        array = frame.to_numpy(dtype=float)
        tree_predictions = np.stack(
            [np.asarray(tree.predict(array), dtype=float) for tree in self.estimators_],
            axis=0,
        )
        if tree_predictions.ndim == 2:
            tree_predictions = tree_predictions[:, :, None]
        model_sd = tree_predictions.std(axis=0, ddof=1) if len(self.estimators_) > 1 else np.zeros_like(mean)
        total = np.sqrt(model_sd**2 + self.residual_sd_**2)
        return mean, total


@dataclass
class TrainedHybrid:
    """Resultado del ajuste: el modelo y la partición usada para evaluarlo."""

    model: HybridModel
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.DataFrame
    y_test: pd.DataFrame
    y_pred: np.ndarray


def train_hybrid(
    frame: pd.DataFrame,
    specs: SpecSet,
    *,
    seed: int = MODEL_SEED,
    test_size: float = 0.20,
) -> TrainedHybrid:
    """Ajusta el modelo híbrido con la semilla y los hiperparámetros de fábrica.

    Es la única implementación del entrenamiento: la usan tanto
    ``scripts/build_assets.py`` como la reconstrucción en tiempo de ejecución.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    x = frame[specs.input_keys]
    y = frame[specs.output_keys]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, shuffle=True
    )

    linear = LinearRegression(**MODEL_PARAMS["linear"])
    linear.fit(x_train, y_train)
    residuals = y_train - linear.predict(x_train)
    forest = RandomForestRegressor(**MODEL_PARAMS["forest"])
    forest.fit(x_train, residuals)

    y_pred = linear.predict(x_test) + forest.predict(x_test)

    # Desviación residual estimada en test: componente de ruido irreducible.
    residual_sd = np.std(y_test.to_numpy() - y_pred, axis=0, ddof=1)
    model = HybridModel(
        linear_model=linear,
        residual_model=forest,
        residual_sd=residual_sd,
        feature_names=specs.input_keys,
        target_names=specs.output_keys,
        linear_weight=MODEL_PARAMS["linear_weight"],
    )
    return TrainedHybrid(
        model=model,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, spec: Any) -> dict:
    """Métricas de regresión y porcentaje dentro de especificación."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    inside = np.ones(len(y_true), dtype=bool)
    if spec.lsl is not None:
        inside &= y_pred >= spec.lsl
    if spec.usl is not None:
        inside &= y_pred <= spec.usl
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "pct_in_spec": round(float(inside.mean()) * 100, 2),
        "mean": round(float(np.mean(y_true)), 4),
        "sd": round(float(np.std(y_true)), 4),
    }


def target_prediction(model: HybridModel, specs: SpecSet) -> dict[str, float]:
    """Predicción en el vector objetivo de la ficha, redondeada a 4 decimales."""
    target = pd.DataFrame([specs.target_vector()], columns=specs.input_keys)
    prediction = np.asarray(model.predict(target))[0]
    return {
        key: round(float(value), 4) for key, value in zip(specs.output_keys, prediction)
    }
