"""Especificaciones de fábrica de OptiRosquilla.

Fuente primaria de los valores que luego se materializan en ``assets/specs.json``.
La app nunca importa este módulo en tiempo de ejecución: solo ``scripts/build_assets.py``
y el editor de especificaciones lo usan como referencia/restauración.
"""

from __future__ import annotations

import math

# key, label, unit, group, target, lsl, usl, step, decimals, help
_INPUTS = [
    (
        "acidez_almidon_yuca",
        "Acidez del almidón de yuca",
        "meq NaOH/100 g",
        "Materias primas",
        3.98,
        2.88,
        4.93,
        0.01,
        2,
        "Acidez titulable del almidón. Valores extremos reducen expansión y aportan sabor ácido.",
    ),
    (
        "poder_expansion_yuca",
        "Poder de expansión de la yuca",
        "cm³/g",
        "Materias primas",
        12.32,
        9.35,
        15.54,
        0.10,
        1,
        "Capacidad de expansión del almidón de yuca; principal palanca de volumen.",
    ),
    (
        "amilosa_maiz_pct",
        "Contenido de amilosa del maíz",
        "%",
        "Materias primas",
        15.29,
        2.11,
        27.56,
        0.10,
        1,
        "La amilosa retrograda y genera fracturas; en exceso endurece la miga.",
    ),
    (
        "humedad_queso",
        "Humedad del queso",
        "%",
        "Materias primas",
        44.22,
        41.05,
        47.52,
        0.01,
        2,
        "Humedad del queso base. Modula plasticidad y riesgo microbiológico.",
    ),
    (
        "carga_micro_queso",
        "Carga microbiológica del queso",
        "log UFC/g",
        "Materias primas",
        3.66,
        2.49,
        4.65,
        0.01,
        2,
        "Carga microbiana inicial; impacta directamente el defecto sensorial.",
    ),
    (
        "ratio_yuca_maiz",
        "Proporción yuca / maíz",
        "ratio",
        "Formulación",
        0.71,
        0.54,
        0.86,
        0.005,
        3,
        "Fracción de almidón de yuca sobre el total. Sube expansión pero también dispersión de tamaño.",
    ),
    (
        "porcentaje_queso",
        "Queso sobre base de harina",
        "%",
        "Formulación",
        47.76,
        37.43,
        58.46,
        0.10,
        1,
        "Cantidad de queso respecto de la harina. Aporta sabor y limita la expansión.",
    ),
    (
        "porcentaje_grasa",
        "Grasa de la formulación",
        "%",
        "Formulación",
        13.45,
        10.04,
        16.62,
        0.10,
        1,
        "Plastificante de la masa. Mejora textura, pero el exceso reduce expansión y aporta sensación grasa.",
    ),
    (
        "temp_horno_c",
        "Temperatura del horno",
        "°C",
        "Horneado",
        207.67,
        191.27,
        224.93,
        0.50,
        1,
        "Temperatura de cámara. Existe un óptimo: por encima se pierde uniformidad.",
    ),
    (
        "tiempo_horno_min",
        "Tiempo de horneado",
        "min",
        "Horneado",
        17.47,
        12.94,
        22.76,
        0.10,
        1,
        "Tiempo efectivo de horneado. Más tiempo uniformiza, pero seca y amarga.",
    ),
]

# key, label, unit, target, lsl, usl, decimals, lower_is_better, help
_OUTPUTS = [
    (
        "expansion_cm3_g",
        "Volumen de expansión",
        "cm³/g",
        3.55,
        3.30,
        3.80,
        2,
        False,
        "Volumen específico de la rosquilla. Ventana de ficha: 3,30–3,80 cm³/g.",
    ),
    (
        "fracturabilidad_pct",
        "Fracturabilidad",
        "%",
        1.85,
        None,
        4.00,
        2,
        True,
        "Porcentaje de piezas fracturadas. Criterio: ≤ 4 %.",
    ),
    (
        "defecto_sensorial",
        "Defecto sensorial (agrio/amargo)",
        "/10",
        0.50,
        None,
        1.50,
        2,
        True,
        "Intensidad de defecto percibido. Criterio: ≤ 1,5 / 10.",
    ),
    (
        "cv_tamano_pct",
        "Variabilidad de tamaño (CV)",
        "%",
        4.10,
        None,
        5.50,
        2,
        True,
        "Coeficiente de variación del diámetro. Criterio: ≤ 5,5 %.",
    ),
]


def _snap(value: float, step: float, mode: str) -> float:
    factor = 1.0 / step
    if mode == "floor":
        return round(math.floor(value * factor) / factor, 6)
    return round(math.ceil(value * factor) / factor, 6)


def _domain(lsl: float, usl: float, step: float, key: str) -> tuple[float, float]:
    span = usl - lsl
    low = lsl - 0.15 * span
    high = usl + 0.15 * span
    if key == "amilosa_maiz_pct":
        low = 0.0
    low = _snap(low, step, "floor")
    high = _snap(high, step, "ceil")
    return max(0.0, low), high


def default_specs_payload() -> dict:
    inputs = []
    for key, label, unit, group, target, lsl, usl, step, decimals, help_text in _INPUTS:
        domain_min, domain_max = _domain(lsl, usl, step, key)
        inputs.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "group": group,
                "target": target,
                "lsl": lsl,
                "usl": usl,
                "domain_min": domain_min,
                "domain_max": domain_max,
                "step": step,
                "decimals": decimals,
                "help": help_text,
                "lower_is_better": False,
            }
        )

    outputs = []
    for key, label, unit, target, lsl, usl, decimals, lower_is_better, help_text in _OUTPUTS:
        outputs.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "group": "Calidad",
                "target": target,
                "lsl": lsl,
                "usl": usl,
                "domain_min": None,
                "domain_max": None,
                "step": 0.01,
                "decimals": decimals,
                "help": help_text,
                "lower_is_better": lower_is_better,
            }
        )

    return {
        "version": "2.0.0",
        "updated_at": "2026-12-11",
        "inputs": inputs,
        "outputs": outputs,
    }
