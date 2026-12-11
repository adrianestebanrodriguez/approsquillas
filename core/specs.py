"""Modelo de especificaciones de entrada y salida.

Toda la app consume ``SpecSet``. No hay límites ni unidades fuera de este objeto.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_OUT = "out"

WARN_FRACTION = 0.05  # 5 % del rango cerca del límite


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class VariableSpec:
    key: str
    label: str
    unit: str = ""
    group: str = ""
    target: float = 0.0
    lsl: float | None = None
    usl: float | None = None
    domain_min: float | None = None
    domain_max: float | None = None
    step: float = 0.01
    decimals: int = 2
    help: str = ""
    lower_is_better: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", str(self.key).strip())
        object.__setattr__(self, "label", str(self.label).strip())
        object.__setattr__(self, "unit", str(self.unit or "").strip())
        object.__setattr__(self, "group", str(self.group or "").strip())
        object.__setattr__(self, "help", str(self.help or "").strip())
        object.__setattr__(self, "target", float(self.target))
        object.__setattr__(self, "step", float(self.step))
        object.__setattr__(self, "decimals", int(self.decimals))
        object.__setattr__(self, "lower_is_better", bool(self.lower_is_better))
        if self.lsl is not None:
            object.__setattr__(self, "lsl", float(self.lsl))
        if self.usl is not None:
            object.__setattr__(self, "usl", float(self.usl))
        if self.domain_min is not None:
            object.__setattr__(self, "domain_min", float(self.domain_min))
        if self.domain_max is not None:
            object.__setattr__(self, "domain_max", float(self.domain_max))

    @property
    def has_lsl(self) -> bool:
        return self.lsl is not None

    @property
    def span(self) -> float:
        if self.lsl is not None and self.usl is not None:
            span = self.usl - self.lsl
        elif self.usl is not None:
            span = abs(self.usl - self.target)
        elif self.lsl is not None:
            span = abs(self.target - self.lsl)
        else:
            span = 0.0
        return span if span > 0 else 1.0

    @property
    def label_with_unit(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label

    def contains(self, value: float) -> bool:
        if self.lsl is not None and value < self.lsl:
            return False
        if self.usl is not None and value > self.usl:
            return False
        return True

    def normalized_position(self, value: float) -> float:
        """Posición 0..1 dentro de la banda LSL-USL (o 0..USL si no hay LSL)."""
        low = self.lsl if self.lsl is not None else 0.0
        high = self.usl if self.usl is not None else low + self.span
        if high <= low:
            return 0.0
        return min(1.0, max(0.0, (value - low) / (high - low)))

    def normalized_margin(self, value: float) -> float:
        """0 = pegado al límite, 1 = centro de la banda."""
        distances = []
        if self.lsl is not None:
            distances.append((value - self.lsl) / self.span)
        if self.usl is not None:
            distances.append((self.usl - value) / self.span)
        if not distances:
            return 1.0
        return max(0.0, min(1.0, min(distances)))

    def to_payload(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "unit": self.unit,
            "group": self.group,
            "target": self.target,
            "lsl": self.lsl,
            "usl": self.usl,
            "domain_min": self.domain_min,
            "domain_max": self.domain_max,
            "step": self.step,
            "decimals": self.decimals,
            "help": self.help,
            "lower_is_better": self.lower_is_better,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "VariableSpec":
        return cls(
            key=payload["key"],
            label=payload.get("label", payload["key"]),
            unit=payload.get("unit", ""),
            group=payload.get("group", ""),
            target=payload.get("target", 0.0),
            lsl=payload.get("lsl"),
            usl=payload.get("usl"),
            domain_min=payload.get("domain_min"),
            domain_max=payload.get("domain_max"),
            step=payload.get("step", 0.01),
            decimals=payload.get("decimals", 2),
            help=payload.get("help", ""),
            lower_is_better=payload.get("lower_is_better", False),
        )


@dataclass(frozen=True)
class SpecSet:
    version: str
    updated_at: str
    inputs: tuple[VariableSpec, ...]
    outputs: tuple[VariableSpec, ...]

    # ---------------------------------------------------------------- índices
    @property
    def input_map(self) -> dict[str, VariableSpec]:
        return {spec.key: spec for spec in self.inputs}

    @property
    def output_map(self) -> dict[str, VariableSpec]:
        return {spec.key: spec for spec in self.outputs}

    @property
    def input_keys(self) -> list[str]:
        return [spec.key for spec in self.inputs]

    @property
    def output_keys(self) -> list[str]:
        return [spec.key for spec in self.outputs]

    @property
    def groups(self) -> list[str]:
        seen: list[str] = []
        for spec in self.inputs:
            if spec.group and spec.group not in seen:
                seen.append(spec.group)
        return seen

    def get_input(self, key: str) -> VariableSpec:
        try:
            return self.input_map[key]
        except KeyError as exc:
            raise KeyError(f"Variable de entrada desconocida: {key}") from exc

    def get_output(self, key: str) -> VariableSpec:
        try:
            return self.output_map[key]
        except KeyError as exc:
            raise KeyError(f"Variable de salida desconocida: {key}") from exc

    # ------------------------------------------------------------- vectores
    def target_vector(self) -> dict[str, float]:
        return {spec.key: spec.target for spec in self.inputs}

    def lsl_vector(self) -> dict[str, float | None]:
        return {spec.key: spec.lsl for spec in self.inputs}

    def usl_vector(self) -> dict[str, float | None]:
        return {spec.key: spec.usl for spec in self.inputs}

    def domain_bounds(self) -> tuple[dict[str, float], dict[str, float]]:
        lows: dict[str, float] = {}
        highs: dict[str, float] = {}
        for spec in self.inputs:
            low = spec.domain_min if spec.domain_min is not None else (spec.lsl or spec.target * 0.5)
            high = spec.domain_max if spec.domain_max is not None else (spec.usl or spec.target * 1.5)
            lows[spec.key] = float(low)
            highs[spec.key] = float(high)
        return lows, highs

    def target_outputs(self) -> dict[str, float]:
        return {spec.key: spec.target for spec in self.outputs}

    # ----------------------------------------------------------- validación
    def validate(self) -> list[str]:
        errors: list[str] = []
        for collection_name, collection in (("entrada", self.inputs), ("salida", self.outputs)):
            keys = [spec.key for spec in collection]
            if len(keys) != len(set(keys)):
                errors.append(f"Hay claves duplicadas en las variables de {collection_name}.")
            for spec in collection:
                prefix = f"[{collection_name}:{spec.key}]"
                if not spec.key:
                    errors.append(f"{prefix} clave vacía.")
                if not spec.label:
                    errors.append(f"{prefix} etiqueta vacía.")
                if not _is_finite(spec.target):
                    errors.append(f"{prefix} target no es finito.")
                if spec.lsl is not None and not _is_finite(spec.lsl):
                    errors.append(f"{prefix} LSL no es finito.")
                if spec.usl is not None and not _is_finite(spec.usl):
                    errors.append(f"{prefix} USL no es finito.")
                if spec.lsl is not None and spec.usl is not None and spec.lsl >= spec.usl:
                    errors.append(f"{prefix} LSL ({spec.lsl}) debe ser menor que USL ({spec.usl}).")
                if spec.lsl is not None and spec.target < spec.lsl:
                    errors.append(f"{prefix} target ({spec.target}) está por debajo del LSL ({spec.lsl}).")
                if spec.usl is not None and spec.target > spec.usl:
                    errors.append(f"{prefix} target ({spec.target}) está por encima del USL ({spec.usl}).")
                if spec.step <= 0:
                    errors.append(f"{prefix} el paso debe ser positivo.")
                if not 0 <= spec.decimals <= 4:
                    errors.append(f"{prefix} los decimales deben estar entre 0 y 4.")
                if collection_name == "entrada":
                    if spec.domain_min is None or spec.domain_max is None:
                        errors.append(f"{prefix} falta el dominio de entrenamiento.")
                    elif spec.domain_min >= spec.domain_max:
                        errors.append(f"{prefix} dominio inválido ({spec.domain_min} ≥ {spec.domain_max}).")
                    elif not (spec.domain_min <= spec.target <= spec.domain_max):
                        errors.append(f"{prefix} el target queda fuera del dominio del modelo.")
        return errors

    def validate_input_values(
        self, values: Mapping[str, Any], strict_domain: bool = True
    ) -> tuple[list[str], list[str]]:
        """Devuelve (errores, advertencias)."""
        errors: list[str] = []
        warnings: list[str] = []
        for key in self.input_keys:
            if key not in values:
                errors.append(f"Falta la variable «{key}».")
                continue
            try:
                value = float(values[key])
            except (TypeError, ValueError):
                errors.append(f"«{self.get_input(key).label}» no es numérico.")
                continue
            if not math.isfinite(value):
                errors.append(f"«{self.get_input(key).label}» no es un número finito.")
                continue
            spec = self.get_input(key)
            if strict_domain:
                low = spec.domain_min if spec.domain_min is not None else -math.inf
                high = spec.domain_max if spec.domain_max is not None else math.inf
                if not low <= value <= high:
                    errors.append(
                        f"«{spec.label}» = {value:g} está fuera del dominio del modelo "
                        f"[{low:g}, {high:g}]."
                    )
            if spec.lsl is not None and value < spec.lsl:
                warnings.append(f"«{spec.label}» está por debajo del LSL de ficha ({spec.lsl:g}).")
            if spec.usl is not None and value > spec.usl:
                warnings.append(f"«{spec.label}» está por encima del USL de ficha ({spec.usl:g}).")
        return errors, warnings

    def coerce_inputs(self, values: Mapping[str, Any]) -> dict[str, float]:
        return {key: float(values[key]) for key in self.input_keys}

    # --------------------------------------------------------- serialización
    def to_payload(self) -> dict:
        return {
            "version": self.version,
            "updated_at": self.updated_at,
            "inputs": [spec.to_payload() for spec in self.inputs],
            "outputs": [spec.to_payload() for spec in self.outputs],
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "SpecSet":
        inputs = tuple(VariableSpec.from_payload(item) for item in payload.get("inputs", []))
        outputs = tuple(VariableSpec.from_payload(item) for item in payload.get("outputs", []))
        return cls(
            version=str(payload.get("version", "0.0.0")),
            updated_at=str(payload.get("updated_at", "")),
            inputs=inputs,
            outputs=outputs,
        )

    @classmethod
    def default(cls) -> "SpecSet":
        from core.default_specs import default_specs_payload

        return cls.from_payload(default_specs_payload())

    @classmethod
    def load(cls, path: str | Path) -> "SpecSet":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        specs = cls.from_payload(payload)
        errors = specs.validate()
        if errors:
            raise ValueError("Especificaciones inválidas:\n- " + "\n- ".join(errors))
        return specs

    def save(self, path: str | Path) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("No se pueden guardar especificaciones inválidas:\n- " + "\n- ".join(errors))
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.to_payload(), handle, ensure_ascii=False, indent=2)
        tmp.replace(target)


def specs_to_rows(specs: Iterable[VariableSpec]) -> list[dict]:
    return [
        {
            "key": spec.key,
            "label": spec.label,
            "unit": spec.unit,
            "group": spec.group,
            "target": spec.target,
            "lsl": spec.lsl,
            "usl": spec.usl,
            "domain_min": spec.domain_min,
            "domain_max": spec.domain_max,
            "step": spec.step,
            "decimals": spec.decimals,
            "lower_is_better": spec.lower_is_better,
        }
        for spec in specs
    ]
