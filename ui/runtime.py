"""Recursos compartidos de la aplicación: assets y muestra de test."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.assets import Assets, load_assets
from core.config import TEST_SAMPLE_PATH


@st.cache_resource(
    show_spinner="Cargando modelo y especificaciones (si el .joblib no es compatible, se reentrena)…"
)
def get_assets() -> Assets:
    """Carga única por proceso: modelo, especificaciones y metadatos."""
    return load_assets()


def refresh_assets() -> Assets:
    """Invalida la caché y vuelve a cargar desde disco (tras editar specs)."""
    get_assets.clear()
    return get_assets()


@st.cache_data(show_spinner=False)
def get_test_sample() -> pd.DataFrame:
    if not TEST_SAMPLE_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(TEST_SAMPLE_PATH)
