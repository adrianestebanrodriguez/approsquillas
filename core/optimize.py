"""Diseño inverso: encontrar formulaciones que cumplen la ficha.

Búsqueda evolutiva vectorizada (DE/rand/1/bin) + refinamiento local. No depende de
scipy y es determinista para una semilla dada.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from core.predict import classify_status, verdict_for_row
from core.specs import SpecSet

DEFAULT_SEED = 20261211


@dataclass
class OptimizationResult:
    candidates: pd.DataFrame
    best: dict
    current_score: float
    best_score: float
    evaluations: int
    seed: int
    weights: dict[str, float]
    locked: dict[str, float]
    targets: dict[str, float]

    @property
    def improvement_pct(self) -> float:
        if self.current_score <= 0:
            return 0.0
        return max(0.0, (self.current_score - self.best_score) / self.current_score * 100)


def _normalized_weights(specs: SpecSet, weights: Mapping[str, float] | None) -> dict[str, float]:
    if weights is None:
        raw = {key: 1.0 for key in specs.output_keys}
    else:
        raw = {key: max(0.0, float(weights.get(key, 0.0))) for key in specs.output_keys}
    total = sum(raw.values())
    if total <= 0:
        raw = {key: 1.0 for key in specs.output_keys}
        total = float(len(raw))
    return {key: value / total for key, value in raw.items()}


def _objective(
    predictions: np.ndarray,
    specs: SpecSet,
    weights: Mapping[str, float],
) -> np.ndarray:
    score = np.zeros(len(predictions), dtype=float)
    for index, spec in enumerate(specs.outputs):
        weight = weights.get(spec.key, 0.0)
        span = spec.span
        if weight > 0:
            error = (predictions[:, index] - spec.target) / span
            score += weight * error**2
        if spec.lsl is not None:
            violation = np.maximum(0.0, spec.lsl - predictions[:, index]) / span
            score += 100.0 * violation**2
        if spec.usl is not None:
            violation = np.maximum(0.0, predictions[:, index] - spec.usl) / span
            score += 100.0 * violation**2
    return score


def _weighted_distance(predictions: np.ndarray, specs: SpecSet, weights: Mapping[str, float]) -> np.ndarray:
    distance = np.zeros(len(predictions), dtype=float)
    for index, spec in enumerate(specs.outputs):
        weight = weights.get(spec.key, 0.0)
        if weight > 0:
            distance += weight * np.abs(predictions[:, index] - spec.target) / spec.span
    return distance


def _predict_frame(model, frame: pd.DataFrame) -> np.ndarray:
    predictions = np.asarray(model.predict(frame), dtype=float)
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    return predictions


def _select_diverse(
    frame: pd.DataFrame,
    scores: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    top_n: int,
    min_distance: float = 0.06,
) -> np.ndarray:
    order = np.argsort(scores)
    span = np.where(highs > lows, highs - lows, 1.0)
    selected: list[int] = []
    for index in order:
        normalized = (frame.iloc[index].to_numpy(dtype=float) - lows) / span
        if all(
            np.linalg.norm(normalized - (frame.iloc[other].to_numpy(dtype=float) - lows) / span)
            >= min_distance
            for other in selected
        ):
            selected.append(int(index))
        if len(selected) >= top_n:
            break
    if len(selected) < top_n:
        for index in order:
            if int(index) not in selected:
                selected.append(int(index))
            if len(selected) >= top_n:
                break
    return np.asarray(selected, dtype=int)


def optimize_formulation(
    model,
    specs: SpecSet,
    current: Mapping[str, float],
    weights: Mapping[str, float] | None = None,
    locked: Mapping[str, float] | None = None,
    seed: int = DEFAULT_SEED,
    population: int = 220,
    generations: int = 45,
    top_n: int = 5,
) -> OptimizationResult:
    rng = np.random.default_rng(seed)
    keys = specs.input_keys
    n_var = len(keys)
    lows_dict, highs_dict = specs.domain_bounds()
    lows = np.array([lows_dict[key] for key in keys], dtype=float)
    highs = np.array([highs_dict[key] for key in keys], dtype=float)
    span = highs - lows
    target = np.array([specs.get_input(key).target for key in keys], dtype=float)

    locked = dict(locked or {})
    locked_mask = np.array([key in locked for key in keys], dtype=bool)
    locked_values = np.array([float(locked.get(key, target[i])) for i, key in enumerate(keys)])
    locked_values = np.clip(locked_values, lows, highs)

    weights_norm = _normalized_weights(specs, weights)

    def clip_and_lock(matrix: np.ndarray) -> np.ndarray:
        matrix = np.clip(matrix, lows, highs)
        if locked_mask.any():
            matrix[:, locked_mask] = locked_values[locked_mask]
        return matrix

    # Población inicial: mezcla uniforme y concentrada alrededor del target.
    n_normal = int(population * 0.65)
    pop = rng.uniform(lows, highs, size=(population, n_var))
    pop[:n_normal] = np.clip(
        rng.normal(target, 0.18 * np.where(span > 0, span, 1.0), size=(n_normal, n_var)),
        lows,
        highs,
    )
    pop = clip_and_lock(pop)
    pop_frame = pd.DataFrame(pop, columns=keys)
    pop_pred = _predict_frame(model, pop_frame)
    pop_score = _objective(pop_pred, specs, weights_norm)

    pool_x: list[np.ndarray] = [pop.copy()]
    evaluations = population

    f_weight = 0.7
    crossover = 0.85
    for _ in range(generations):
        idx = rng.integers(0, population, size=(population, 3))
        mutant = pop[idx[:, 0]] + f_weight * (pop[idx[:, 1]] - pop[idx[:, 2]])
        mutant = clip_and_lock(mutant)
        cross_mask = rng.random((population, n_var)) < crossover
        cross_mask[np.arange(population), rng.integers(0, n_var, population)] = True
        trial = np.where(cross_mask, mutant, pop)
        trial = clip_and_lock(trial)
        trial_frame = pd.DataFrame(trial, columns=keys)
        trial_pred = _predict_frame(model, trial_frame)
        trial_score = _objective(trial_pred, specs, weights_norm)
        better = trial_score < pop_score
        pop[better] = trial[better]
        pop_pred[better] = trial_pred[better]
        pop_score[better] = trial_score[better]
        evaluations += population

    pool_x.append(pop.copy())

    best_index = int(np.argmin(pop_score))
    best_x = pop[best_index].copy()
    best_score = float(pop_score[best_index])

    # Refinamiento local multiescala.
    for sigma in (0.12, 0.05, 0.02):
        candidates = best_x + rng.normal(0.0, sigma * np.where(span > 0, span, 1.0), size=(1200, n_var))
        candidates = clip_and_lock(candidates)
        candidates_frame = pd.DataFrame(candidates, columns=keys)
        candidates_pred = _predict_frame(model, candidates_frame)
        candidates_score = _objective(candidates_pred, specs, weights_norm)
        evaluations += len(candidates)
        pool_x.append(candidates)
        local_best = int(np.argmin(candidates_score))
        if candidates_score[local_best] < best_score:
            best_score = float(candidates_score[local_best])
            best_x = candidates[local_best].copy()

    pool_frame = pd.DataFrame(
        np.vstack(pool_x + [best_x.reshape(1, -1)]), columns=keys
    )
    pool_frame = pool_frame.drop_duplicates().reset_index(drop=True)
    pool_predictions = _predict_frame(model, pool_frame)
    pool_score = _objective(pool_predictions, specs, weights_norm)
    pool_distance = _weighted_distance(pool_predictions, specs, weights_norm)

    selected = _select_diverse(pool_frame, pool_score, lows, highs, top_n=top_n)
    selected_frame = pool_frame.iloc[selected].reset_index(drop=True)
    selected_pred = pool_predictions[selected]
    selected_score = pool_score[selected]
    selected_distance = pool_distance[selected]

    candidates = selected_frame.copy()
    for index, spec in enumerate(specs.outputs):
        candidates[spec.key] = selected_pred[:, index]
        candidates[f"estado_{spec.key}"] = [
            classify_status(spec, float(value)) for value in selected_pred[:, index]
        ]
    verdicts = [
        verdict_for_row(specs, selected_pred[row]) for row in range(len(selected_pred))
    ]
    candidates["dictamen"] = [item[0] for item in verdicts]
    candidates["causas"] = [" · ".join(item[1]) if item[1] else "Sin desviaciones" for item in verdicts]
    candidates["score"] = selected_score
    candidates["distancia"] = selected_distance
    candidates = candidates.sort_values("score").reset_index(drop=True)

    current_frame = pd.DataFrame(
        [{key: float(current[key]) for key in keys}], columns=keys
    )
    current_pred = _predict_frame(model, current_frame)
    current_score = float(_objective(current_pred, specs, weights_norm)[0])

    best_row = candidates.iloc[0]
    best = {
        "inputs": {key: float(best_row[key]) for key in keys},
        "predictions": {
            spec.key: float(best_row[spec.key]) for spec in specs.outputs
        },
        "score": float(best_row["score"]),
        "distance": float(best_row["distancia"]),
        "verdict": str(best_row["dictamen"]),
    }

    return OptimizationResult(
        candidates=candidates,
        best=best,
        current_score=current_score,
        best_score=float(best_row["score"]),
        evaluations=evaluations,
        seed=seed,
        weights=weights_norm,
        locked={key: float(value) for key, value in locked.items()},
        targets={spec.key: spec.target for spec in specs.outputs},
    )


def _pareto_front(x: np.ndarray, y: np.ndarray, x_maximize: bool, y_maximize: bool) -> np.ndarray:
    px = -x if x_maximize else x
    py = -y if y_maximize else y
    order = np.lexsort((py, px))
    frontier: list[int] = []
    best_y = np.inf
    for index in order:
        if py[index] < best_y - 1e-12:
            frontier.append(int(index))
            best_y = float(py[index])
    return np.asarray(frontier, dtype=int)


def pareto_sample(
    model,
    specs: SpecSet,
    x_key: str,
    y_key: str,
    n: int = 4000,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 7)
    lows, highs = specs.domain_bounds()
    frame = pd.DataFrame(
        {key: rng.uniform(lows[key], highs[key], n) for key in specs.input_keys}
    )
    predictions = _predict_frame(model, frame)
    x_index = specs.output_keys.index(x_key)
    y_index = specs.output_keys.index(y_key)
    x_spec = specs.get_output(x_key)
    y_spec = specs.get_output(y_key)

    data = pd.DataFrame(
        {
            "x": predictions[:, x_index],
            "y": predictions[:, y_index],
            "x_key": x_key,
            "y_key": y_key,
        }
    )
    front = _pareto_front(
        data["x"].to_numpy(),
        data["y"].to_numpy(),
        x_maximize=not x_spec.lower_is_better,
        y_maximize=not y_spec.lower_is_better,
    )
    data["pareto"] = False
    data.loc[front, "pareto"] = True
    return data
