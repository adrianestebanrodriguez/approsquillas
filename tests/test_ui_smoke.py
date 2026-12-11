"""Prueba de humo: la app arranca y renderiza el simulador con assets reales."""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_app_boots_and_shows_verdict():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=180)
    app.run()

    assert list(app.exception) == []
    assert len(app.slider) == 10
    assert len(app.selectbox) >= 2

    joined = " ".join(block.value for block in app.markdown)
    assert "DICTAMEN" in joined
    assert "APROBADO" in joined
    assert "Volumen de expansión" in joined


def test_batch_page_processes_template():
    from core.assets import load_assets
    from core.batch import template_csv

    specs = load_assets().specs
    source = """
from ui import state
from ui.runtime import get_assets
from ui.pages import lotes
assets = get_assets()
state.ensure_state(assets.specs)
lotes.render()
"""
    app = AppTest.from_string(source, default_timeout=180)
    app.run()
    assert list(app.exception) == []

    app.file_uploader[0].set_value(
        ("lotes.csv", template_csv(specs), "text/csv")
    ).run()
    assert list(app.exception) == []

    process = next(button for button in app.button if "Procesar" in button.label)
    process.click().run()
    assert list(app.exception) == []
    captions = " ".join(caption.value for caption in app.caption)
    assert "3 lotes mostrados de 3" in captions
