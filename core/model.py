"""Modelo híbrido: tendencia lineal + corrección no lineal por bosque.

La parte lineal captura los efectos principales y extrapola de forma estable en los
bordes del dominio; el bosque corrige curvaturas, umbrales e interacciones. La
dispersión entre los árboles del bosque se usa como señal de incertidumbre del modelo.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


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
