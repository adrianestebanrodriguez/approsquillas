"""Pantalla 4 · Editor de especificaciones."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import streamlit as st

from core.config import ALLOW_SPEC_EDIT, SPECS_PATH
from core.formatting import fmt, status_meta
from core.predict import classify_status, predict_formulation
from core.specs import SpecSet, VariableSpec
from ui import state
from ui.components import page_header, section_title, source_note
from ui.runtime import get_assets, refresh_assets

NONCE_KEY = "spec_editor_nonce"


def _edit_allowed() -> bool:
    """Bandera de edición: variable de entorno o secreto de Streamlit Cloud."""
    try:
        secret = st.secrets.get("ORP_ALLOW_SPEC_EDIT")
    except Exception:
        secret = None
    if secret is None:
        return ALLOW_SPEC_EDIT
    return str(secret).strip().lower() not in {"0", "false", "no", "off"}


def _num(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _inputs_frame(specs: SpecSet) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variable": spec.key,
                "Etiqueta": spec.label,
                "Unidad": spec.unit,
                "Objetivo": spec.target,
                "Mínimo": spec.lsl,
                "Máximo": spec.usl,
                "Dominio mín.": spec.domain_min,
                "Dominio máx.": spec.domain_max,
                "Paso": spec.step,
                "Decimales": spec.decimals,
                "Ayuda": spec.help,
            }
            for spec in specs.inputs
        ]
    )


def _outputs_frame(specs: SpecSet) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "variable": spec.key,
                "Etiqueta": spec.label,
                "Unidad": spec.unit,
                "Objetivo": spec.target,
                "Mínimo": spec.lsl,
                "Máximo": spec.usl,
                "Decimales": spec.decimals,
                "Menor es mejor": spec.lower_is_better,
                "Ayuda": spec.help,
            }
            for spec in specs.outputs
        ]
    )


def _bump(version: str) -> str:
    parts = (version or "2.0.0").split(".")
    try:
        parts[-1] = str(int(parts[-1]) + 1)
    except ValueError:
        parts = ["2", "0", "1"]
    return ".".join(parts)


def _build(
    current: SpecSet, inputs_frame: pd.DataFrame, outputs_frame: pd.DataFrame
) -> tuple[SpecSet | None, list[str]]:
    errors: list[str] = []
    inputs: list[VariableSpec] = []
    outputs: list[VariableSpec] = []

    for _, row in inputs_frame.iterrows():
        key = str(row["variable"]).strip()
        inputs.append(
            VariableSpec(
                key=key,
                label=_text(row["Etiqueta"]),
                unit=_text(row["Unidad"]),
                group=current.get_input(key).group if key in current.input_map else "Entrada",
                target=float(row["Objetivo"]),
                lsl=_num(row["Mínimo"]),
                usl=_num(row["Máximo"]),
                domain_min=_num(row["Dominio mín."]),
                domain_max=_num(row["Dominio máx."]),
                step=float(row["Paso"]),
                decimals=int(row["Decimales"]),
                help=_text(row["Ayuda"]),
                lower_is_better=False,
            )
        )

    for _, row in outputs_frame.iterrows():
        key = str(row["variable"]).strip()
        outputs.append(
            VariableSpec(
                key=key,
                label=_text(row["Etiqueta"]),
                unit=_text(row["Unidad"]),
                group="Calidad",
                target=float(row["Objetivo"]),
                lsl=_num(row["Mínimo"]),
                usl=_num(row["Máximo"]),
                step=0.01,
                decimals=int(row["Decimales"]),
                help=_text(row["Ayuda"]),
                lower_is_better=bool(row["Menor es mejor"]),
            )
        )

    draft = SpecSet(
        version=_bump(current.version),
        updated_at=date.today().isoformat(),
        inputs=tuple(inputs),
        outputs=tuple(outputs),
    )
    errors.extend(draft.validate())
    return (None if errors else draft), errors


def _reachability(model, draft: SpecSet) -> pd.DataFrame:
    prediction = predict_formulation(
        model, draft, draft.target_vector(), with_uncertainty=False
    )
    rows = []
    for output in prediction.outputs:
        spec = output.spec
        target_ok = spec.contains(spec.target)
        predicted_ok = spec.contains(output.value)
        rows.append(
            {
                "Criterio": spec.label,
                "Objetivo de ficha": spec.target,
                "Predicción en el target de entradas": round(output.value, spec.decimals),
                "Objetivo dentro de ficha": "Sí" if target_ok else "No",
                "Predicción dentro de ficha": "Sí" if predicted_ok else "No",
                "Estado": status_meta(classify_status(spec, output.value))["label"],
            }
        )
    return pd.DataFrame(rows)


def render() -> None:
    assets = get_assets()
    specs, model = assets.specs, assets.model
    state.ensure_state(specs)
    state.show_flash()
    if NONCE_KEY not in st.session_state:
        st.session_state[NONCE_KEY] = 0
    nonce = st.session_state[NONCE_KEY]

    page_header(
        "Especificaciones de calidad",
        "La ficha es la fuente única de verdad: límites, objetivos, unidades y dominios del modelo.",
        "Especificaciones",
    )
    st.info(
        f"Versión en uso: **{specs.version}** · actualizada el {specs.updated_at}. "
        "El modelo fue entrenado con el dominio de fábrica: ampliar dominios implica extrapolación.",
        icon="ℹ️",
    )
    if not _edit_allowed():
        st.info(
            "Esta instancia está publicada en modo solo lectura: puedes editar y descargar la "
            "ficha para revisarla, pero no guardarla. Un cambio de ficha afectaría a todos los "
            "usuarios de la misma instancia.",
            icon="🔒",
        )

    inputs_tab, outputs_tab = st.tabs(["Variables de entrada", "Criterios de salida"])

    with inputs_tab:
        edited_inputs = st.data_editor(
            _inputs_frame(specs),
            key=f"editor_inputs_{nonce}",
            hide_index=True,
            num_rows="fixed",
            width="stretch",
            disabled=["variable"],
            column_config={
                "variable": st.column_config.TextColumn("Clave", width="small"),
                "Etiqueta": st.column_config.TextColumn(width="medium"),
                "Unidad": st.column_config.TextColumn(width="small"),
                "Objetivo": st.column_config.NumberColumn(format="%.3f"),
                "Mínimo": st.column_config.NumberColumn(format="%.3f"),
                "Máximo": st.column_config.NumberColumn(format="%.3f"),
                "Dominio mín.": st.column_config.NumberColumn(format="%.3f"),
                "Dominio máx.": st.column_config.NumberColumn(format="%.3f"),
                "Paso": st.column_config.NumberColumn(format="%.4f"),
                "Decimales": st.column_config.NumberColumn(min_value=0, max_value=4, step=1),
                "Ayuda": st.column_config.TextColumn(width="large"),
            },
        )

    with outputs_tab:
        edited_outputs = st.data_editor(
            _outputs_frame(specs),
            key=f"editor_outputs_{nonce}",
            hide_index=True,
            num_rows="fixed",
            width="stretch",
            disabled=["variable"],
            column_config={
                "variable": st.column_config.TextColumn("Clave", width="small"),
                "Etiqueta": st.column_config.TextColumn(width="medium"),
                "Unidad": st.column_config.TextColumn(width="small"),
                "Objetivo": st.column_config.NumberColumn(format="%.3f"),
                "Mínimo": st.column_config.NumberColumn(
                    format="%.3f", help="Déjalo vacío si el criterio solo tiene límite superior."
                ),
                "Máximo": st.column_config.NumberColumn(format="%.3f"),
                "Decimales": st.column_config.NumberColumn(min_value=0, max_value=4, step=1),
                "Menor es mejor": st.column_config.CheckboxColumn(),
                "Ayuda": st.column_config.TextColumn(width="large"),
            },
        )

    draft, errors = _build(specs, edited_inputs, edited_outputs)

    section_title("Validación de la ficha")
    if errors:
        st.error(
            "Corrige estos problemas antes de guardar:\n\n"
            + "\n".join(f"- {item}" for item in errors)
        )
    else:
        st.success("La ficha es consistente: LSL < target < USL y targets dentro del dominio.")
        reach = _reachability(model, draft)
        st.dataframe(reach, hide_index=True, width="stretch")
        unreachable = reach[
            (reach["Objetivo dentro de ficha"] == "No")
            | (reach["Predicción dentro de ficha"] == "No")
        ]
        if not unreachable.empty:
            st.warning(
                "Algunos objetivos no son alcanzables con el modelo actual. "
                "El simulador seguirá funcionando, pero el dictamen en el óptimo podría ser "
                "EN LÍMITE o RECHAZADO.",
                icon="⚠️",
            )
        else:
            source_note(
                "Los objetivos de salida son alcanzables en el vector de entradas objetivo. "
                "Esto no garantiza que cualquier lote cumpla."
            )

    save_col, download_col, reset_col = st.columns([1.1, 1.0, 1.0])
    with save_col:
        if st.button(
            "Guardar ficha",
            type="primary",
            width="stretch",
            disabled=draft is None or not _edit_allowed(),
        ):
            assert draft is not None
            try:
                draft.save(SPECS_PATH)
            except Exception as exc:
                st.error(f"No se pudo guardar la ficha: {exc}")
            else:
                refresh_assets()
                st.session_state.pop(state.OPT_KEY, None)
                st.session_state.pop(state.BATCH_KEY, None)
                st.session_state[NONCE_KEY] = nonce + 1
                state.set_flash(
                    f"Ficha v{draft.version} guardada en assets/specs.json. "
                    "El simulador y el optimizador ya la usan.",
                    "success",
                )
                st.rerun()
    with download_col:
        payload = (draft or specs).to_payload()
        st.download_button(
            "Descargar JSON",
            data=json.dumps(payload, ensure_ascii=False, indent=2),
            file_name=f"specs_v{payload['version']}.json",
            mime="application/json",
            width="stretch",
        )
    with reset_col:
        if st.button("Restaurar de fábrica", width="stretch", disabled=not _edit_allowed()):
            default = SpecSet.default()
            default.save(SPECS_PATH)
            refresh_assets()
            st.session_state.pop(state.OPT_KEY, None)
            st.session_state.pop(state.BATCH_KEY, None)
            st.session_state[NONCE_KEY] = nonce + 1
            state.set_flash(
                "Especificaciones de fábrica restauradas. El modelo calibrado vuelve a cumplir la ficha.",
                "success",
            )
            st.rerun()

    with st.expander("Cómo se calcula el dictamen"):
        st.markdown(
            f"""
- **Estado por criterio:** `OK` dentro de la banda y con margen; `EN LÍMITE` dentro
  pero a menos del {int(5)} % del rango de un límite; `FUERA` si cruza LSL o USL.
- **Dictamen del lote:** `RECHAZADO` si algún criterio está fuera; `EN LÍMITE` si
  alguno está cerca del límite; `APROBADO` solo si los cuatro criterios están OK.
- **Mínimo vacío:** el criterio solo tiene límite superior (por ejemplo,
  fracturabilidad ≤ {fmt(specs.get_output("fracturabilidad_pct").usl, 2)} %).
- **Dominio del modelo:** los sliders nunca salen de `Dominio mín.`/`Dominio máx.`;
  así se evita extrapolar fuera de los datos de entrenamiento.
            """
        )
