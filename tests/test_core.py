"""Pruebas del núcleo de OptiRosquilla Pro."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.assets import load_assets
from core.batch import (
    predict_batch,
    read_batch_csv,
    summary_frame,
    template_csv,
    to_excel_bytes,
    top_causes,
    validate_batch,
)
from core.optimize import optimize_formulation, pareto_sample
from core.predict import (
    VERDICT_APPROVED,
    VERDICT_REJECTED,
    VERDICT_WARNING,
    classify_status,
    predict_formulation,
    verdict_for_row,
)
from core.report import build_report
from core.sensitivity import surface_2d, sweep_1d, tornado_data
from core.specs import STATUS_OK, STATUS_OUT, STATUS_WARN, SpecSet


@pytest.fixture(scope="session")
def assets():
    return load_assets()


@pytest.fixture(scope="session")
def specs(assets) -> SpecSet:
    return assets.specs


@pytest.fixture(scope="session")
def model(assets):
    return assets.model


# --------------------------------------------------------------------- specs
def test_default_specs_are_valid():
    specs = SpecSet.default()
    assert specs.validate() == []
    assert len(specs.inputs) == 10
    assert len(specs.outputs) == 4
    for spec in specs.inputs:
        assert spec.domain_min <= spec.target <= spec.domain_max
        assert spec.lsl is not None and spec.usl is not None
        assert spec.lsl <= spec.target <= spec.usl


def test_specs_roundtrip_payload():
    specs = SpecSet.default()
    restored = SpecSet.from_payload(specs.to_payload())
    assert restored.to_payload() == specs.to_payload()
    assert restored.input_keys == specs.input_keys
    assert restored.output_keys == specs.output_keys


def test_invalid_specs_are_detected():
    specs = SpecSet.default()
    payload = specs.to_payload()
    payload["outputs"][0]["lsl"] = payload["outputs"][0]["usl"] + 1
    broken = SpecSet.from_payload(payload)
    assert broken.validate()


def test_target_outside_domain_is_rejected():
    specs = SpecSet.default()
    payload = specs.to_payload()
    payload["inputs"][0]["target"] = payload["inputs"][0]["domain_max"] + 10
    broken = SpecSet.from_payload(payload)
    errors = broken.validate()
    assert any("dominio" in error for error in errors)


def test_one_sided_spec_is_valid_and_roundtrips():
    payload = SpecSet.default().to_payload()
    payload["outputs"][1]["lsl"] = None
    one_sided = SpecSet.from_payload(payload)
    assert one_sided.validate() == []
    spec = one_sided.get_output("fracturabilidad_pct")
    assert spec.lsl is None and spec.usl is not None
    assert spec.contains(0.0)
    assert not spec.contains(spec.usl + 0.01)
    assert SpecSet.from_payload(one_sided.to_payload()).get_output(
        "fracturabilidad_pct"
    ).lsl is None


def test_specs_save_and_load(tmp_path):
    specs = SpecSet.default()
    path = tmp_path / "specs.json"
    specs.save(path)
    loaded = SpecSet.load(path)
    assert loaded.version == specs.version
    assert loaded.target_vector() == specs.target_vector()


# -------------------------------------------------------------------- assets
def test_assets_contract(assets):
    assert assets.validate() == []
    assert assets.model.feature_names == assets.specs.input_keys
    assert assets.model.target_names == assets.specs.output_keys
    assert assets.metadata["features"] == assets.specs.input_keys
    assert assets.metadata["targets"] == assets.specs.output_keys
    assert len(assets.metadata["dataset_hash"]) == 64
    assert len(assets.metadata["model_hash"]) == 64
    for spec in assets.specs.outputs:
        assert spec.key in assets.metadata["metrics"]


def test_incompatible_model_is_rebuilt_from_dataset(tmp_path):
    """Un .joblib ilegible (p. ej. otra versión de sklearn) se reentrena solo."""
    import pandas as pd

    from core.assets import load_assets
    from core.config import DATASET_PATH, METADATA_PATH, SPECS_PATH

    dataset = pd.read_csv(DATASET_PATH).head(900)
    dataset_csv = tmp_path / "dataset.csv"
    dataset.to_csv(dataset_csv, index=False)
    bad_model = tmp_path / "model.joblib"
    bad_model.write_bytes(b"esto no es un pickle de sklearn")

    assets = load_assets(
        model_path=bad_model,
        specs_path=SPECS_PATH,
        metadata_path=METADATA_PATH,
        dataset_path=dataset_csv,
    )
    assert assets.model_rebuilt is True
    assert assets.validate() == []
    assert assets.metadata["model_rebuilt"] is True
    prediction = assets.model.predict(dataset[assets.specs.input_keys].head(3))
    assert prediction.shape == (3, len(assets.specs.outputs))
    for spec in assets.specs.outputs:
        assert spec.key in assets.metadata["metrics"]


def test_rebuild_can_be_disabled(tmp_path):
    """Con allow_rebuild=False el error de pickle se propaga como AssetError."""
    from core.assets import AssetError, load_assets
    from core.config import DATASET_PATH, METADATA_PATH, SPECS_PATH

    bad_model = tmp_path / "model.joblib"
    bad_model.write_bytes(b"basura")
    with pytest.raises(AssetError):
        load_assets(
            model_path=bad_model,
            specs_path=SPECS_PATH,
            metadata_path=METADATA_PATH,
            dataset_path=DATASET_PATH,
            allow_rebuild=False,
        )


def test_prediction_at_target_is_approved(model, specs):
    result = predict_formulation(model, specs, specs.target_vector())
    assert result.verdict == VERDICT_APPROVED, result.causes
    for output in result.outputs:
        assert output.spec.contains(output.value)
        assert output.status == STATUS_OK
        assert output.sd >= 0


def test_prediction_is_deterministic_and_order_independent(model, specs):
    values = specs.target_vector()
    first = predict_formulation(model, specs, values, with_uncertainty=False)
    shuffled = {key: values[key] for key in reversed(list(values))}
    second = predict_formulation(model, specs, shuffled, with_uncertainty=False)
    for left, right in zip(first.outputs, second.outputs):
        assert left.value == pytest.approx(right.value, rel=0, abs=1e-12)


def test_invalid_input_raises(model, specs):
    values = specs.target_vector()
    values[specs.input_keys[0]] = specs.get_input(specs.input_keys[0]).domain_max + 100
    with pytest.raises(ValueError):
        predict_formulation(model, specs, values)


def test_dispersion_is_positive(model, specs):
    mean, dispersion = model.predict_with_dispersion(
        pd.DataFrame([specs.target_vector()], columns=specs.input_keys)
    )
    assert mean.shape == (1, len(specs.outputs))
    assert dispersion.shape == (1, len(specs.outputs))
    assert np.all(dispersion >= 0)
    assert np.all(dispersion > 0)


# ---------------------------------------------------------------- dictamen
def test_status_classification(specs):
    expansion = specs.get_output("expansion_cm3_g")
    assert classify_status(expansion, expansion.target) == STATUS_OK
    assert classify_status(expansion, expansion.usl - 0.001) == STATUS_WARN
    assert classify_status(expansion, expansion.usl + 0.01) == STATUS_OUT
    assert classify_status(expansion, expansion.lsl + 0.001) == STATUS_WARN
    assert classify_status(expansion, expansion.lsl - 0.01) == STATUS_OUT

    fracture = specs.get_output("fracturabilidad_pct")
    assert classify_status(fracture, fracture.usl - 1.0) == STATUS_OK
    assert classify_status(fracture, fracture.usl - 0.01) == STATUS_WARN
    assert classify_status(fracture, fracture.usl + 0.01) == STATUS_OUT


def test_verdict_rules(specs):
    approved = [spec.target for spec in specs.outputs]
    verdict, causes = verdict_for_row(specs, approved)
    assert verdict == VERDICT_APPROVED and causes == []

    warned = approved.copy()
    warned[0] = specs.outputs[0].usl - 0.001
    verdict, causes = verdict_for_row(specs, warned)
    assert verdict == VERDICT_WARNING and causes

    rejected = approved.copy()
    rejected[0] = specs.outputs[0].usl + 0.5
    verdict, causes = verdict_for_row(specs, rejected)
    assert verdict == VERDICT_REJECTED and causes


# ----------------------------------------------------------------- optimizer
def test_optimizer_improves_and_respects_locks(model, specs):
    current = specs.target_vector()
    locked_key = "temp_horno_c"
    locked_value = round(current[locked_key], 1)
    result = optimize_formulation(
        model,
        specs,
        current=current,
        weights={"expansion_cm3_g": 2.0},
        locked={locked_key: locked_value},
        population=40,
        generations=6,
        top_n=3,
    )
    assert len(result.candidates) == 3
    assert result.best_score <= result.current_score + 1e-9
    assert result.evaluations > 0
    assert np.allclose(result.candidates[locked_key], locked_value, atol=1e-9)
    assert set(result.candidates["dictamen"]).issubset(
        {VERDICT_APPROVED, VERDICT_WARNING, VERDICT_REJECTED}
    )
    assert result.best["verdict"] == result.candidates.iloc[0]["dictamen"]


def test_pareto_sample_is_subset(model, specs):
    frame = pareto_sample(model, specs, "expansion_cm3_g", "cv_tamano_pct", n=400)
    assert len(frame) == 400
    assert frame["pareto"].any()
    assert frame["pareto"].dtype == bool
    dominant = frame[frame["pareto"]]
    assert dominant["x"].max() >= dominant["x"].min()


# --------------------------------------------------------------- sensitivity
def test_sensitivity_outputs(model, specs):
    base = specs.target_vector()
    tornado = tornado_data(model, specs, base, "expansion_cm3_g", pct=0.10)
    assert len(tornado) == len(specs.inputs)
    assert (tornado["impact"] >= 0).all()

    sweep = sweep_1d(model, specs, base, "temp_horno_c", "expansion_cm3_g", n=25)
    assert len(sweep) == 25
    assert sweep["y"].notna().all()

    surface = surface_2d(
        model, specs, base, "temp_horno_c", "tiempo_horno_min", "expansion_cm3_g", n=12
    )
    assert surface["z"].shape == (12, 12)
    assert np.isfinite(surface["z"]).all()


# --------------------------------------------------------------------- batch
def test_batch_template_roundtrip(specs):
    data = template_csv(specs)
    frame = read_batch_csv(BytesIO(data), specs)
    assert list(frame.columns) == ["lote_id"] + specs.input_keys
    assert len(frame) == 3
    validation = validate_batch(frame, specs)
    assert validation.n_valid == 3
    assert validation.errors.empty


def test_batch_validation_rejects_bad_rows(specs):
    frame = read_batch_csv(BytesIO(template_csv(specs)), specs)
    bad = frame.iloc[0].to_dict()
    bad["lote_id"] = "L-MALO"
    bad[specs.input_keys[0]] = "no-numérico"
    out_of_domain = frame.iloc[1].to_dict()
    out_of_domain["lote_id"] = "L-FUERA"
    out_of_domain[specs.input_keys[1]] = specs.get_input(specs.input_keys[1]).domain_max + 50
    frame = pd.concat([frame, pd.DataFrame([bad, out_of_domain])], ignore_index=True)

    validation = validate_batch(frame, specs)
    assert validation.n_valid == 3
    assert len(validation.errors) >= 2
    assert set(validation.errors["columna"]).issuperset(
        {specs.input_keys[0], specs.input_keys[1]}
    )


def test_batch_prediction_and_excel(model, specs):
    frame = read_batch_csv(BytesIO(template_csv(specs)), specs)
    validation = validate_batch(frame, specs)
    results = predict_batch(model, specs, validation.clean)

    assert len(results) == len(validation.clean)
    assert set(results["dictamen"]).issubset(
        {VERDICT_APPROVED, VERDICT_WARNING, VERDICT_REJECTED}
    )
    for spec in specs.outputs:
        assert spec.key in results.columns
        assert f"sd_{spec.key}" in results.columns
        assert f"estado_{spec.key}" in results.columns

    summary = summary_frame(results, specs)
    assert "Lotes procesados" in set(summary["concepto"])
    causes = top_causes(results)
    assert list(causes.columns) == ["causa", "lotes"]

    blob = to_excel_bytes(results, summary, specs)
    assert isinstance(blob, bytes)
    assert blob[:2] == b"PK"
    assert len(blob) > 5000


# ------------------------------------------------------------ UI rendering
def _first_content_line(value: str) -> str:
    return next(line for line in value.splitlines() if line.strip())


def test_html_blocks_are_not_markdown_code_blocks(model, specs):
    """Un bloque HTML con sangría inicial se renderiza como texto: debe ir a columna 0."""
    import streamlit as st

    from ui import components

    result = predict_formulation(model, specs, specs.target_vector())
    card = components.kpi_card(result, result.outputs[0])
    assert _first_content_line(card).startswith("<div")
    assert not _first_content_line(card).startswith((" ", "\t"))

    captured: dict[str, str] = {}
    original = st.markdown

    def fake_markdown(body, *args, **kwargs):
        captured["body"] = body

    st.markdown = fake_markdown
    try:
        components.apply_style()
        style = captured["body"]
        components.verdict_banner(result)
        banner = captured["body"]
    finally:
        st.markdown = original

    assert _first_content_line(style).startswith("<style")
    assert not _first_content_line(style).startswith((" ", "\t"))
    assert _first_content_line(banner).startswith("<div")
    assert not _first_content_line(banner).startswith((" ", "\t"))
    assert "DICTAMEN" in banner and "criterios OK" in banner

    # Un banner con causas no debe introducir líneas vacías: romperían el bloque HTML.
    assert "\n" not in banner
    assert not any(not line.strip() for line in banner.splitlines())

    fake_result = SimpleNamespace(
        verdict="RECHAZADO",
        causes=["Expansión fuera de especificación."],
        outputs=[SimpleNamespace(status=STATUS_OUT)] * len(specs.outputs),
    )
    st.markdown = fake_markdown
    try:
        components.verdict_banner(fake_result)
        rejected = captured["body"]
    finally:
        st.markdown = original
    assert "Expansión fuera de especificación." in rejected
    assert "\n" not in rejected


# -------------------------------------------------------------------- report
def test_report_is_self_contained(model, specs, assets):
    result = predict_formulation(model, specs, specs.target_vector())
    html = build_report(
        result, specs, assets.metadata, specs.target_vector(), "L-TEST-01"
    )
    assert "L-TEST-01" in html
    assert "APROBADO" in html
    assert "DICTAMEN" in html
    assert "Aviso" in html
    assert "http://" not in html and "https://" not in html
    assert assets.metadata["model_version"] in html
