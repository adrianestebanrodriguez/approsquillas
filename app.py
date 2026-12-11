"""OptiRosquilla Pro · aplicación Streamlit.

Ejecutar con:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from core.assets import AssetError
from core.config import APP_NAME, APP_VERSION, DISCLAIMER
from ui import state
from ui.components import apply_style
from ui.pages import especificaciones, lotes, modelo, optimizador, sensibilidad, simulador
from ui.runtime import get_assets

st.set_page_config(
    page_title="OptiRosquilla Pro",
    page_icon="🥯",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_style()

try:
    assets = get_assets()
except AssetError as exc:
    st.error("No se pudieron cargar los assets de la aplicación.")
    st.exception(exc)
    st.code("python scripts/build_assets.py --force", language="bash")
    st.stop()

state.ensure_state(assets.specs)


def _reset(specs) -> None:  # pragma: no cover - callback de UI
    state.apply_formulation(specs, specs.target_vector())
    st.session_state.pop(state.OPT_KEY, None)
    state.set_flash("Formulación reiniciada al óptimo de ficha.", "success")


with st.sidebar:
    st.markdown(
        f"<div style='font-size:1.18rem;font-weight:800;letter-spacing:-0.02em'>🥯 {APP_NAME}</div>"
        "<div style='font-size:0.72rem;color:#6b7280;letter-spacing:0.08em;text-transform:uppercase'>"
        "Simulación y control de calidad</div>",
        unsafe_allow_html=True,
    )
    st.write("")

page_defs = [
    (
        "simulador",
        st.Page(
            simulador.render,
            title="Simulador",
            icon="🧪",
            url_path="simulador",
            default=True,
        ),
    ),
    (
        "optimizador",
        st.Page(
            optimizador.render,
            title="Optimizador",
            icon="🎯",
            url_path="optimizador",
        ),
    ),
    (
        "sensibilidad",
        st.Page(
            sensibilidad.render,
            title="Sensibilidad",
            icon="📈",
            url_path="sensibilidad",
        ),
    ),
    (
        "especificaciones",
        st.Page(
            especificaciones.render,
            title="Especificaciones",
            icon="📋",
            url_path="especificaciones",
        ),
    ),
    (
        "lotes",
        st.Page(
            lotes.render,
            title="Lotes masivos",
            icon="📦",
            url_path="lotes",
        ),
    ),
    (
        "modelo",
        st.Page(
            modelo.render,
            title="Modelo",
            icon="🔬",
            url_path="modelo",
        ),
    ),
]
st.session_state[state.PAGES_KEY] = {page_id: page for page_id, page in page_defs}

navigation = st.navigation([page for _, page in page_defs], position="sidebar")

with st.sidebar:
    st.divider()
    st.button(
        "Reiniciar formulación",
        on_click=_reset,
        args=(assets.specs,),
        width="stretch",
    )
    st.caption(f"App v{APP_VERSION} · ficha v{assets.specs.version}")
    if assets.model_rebuilt:
        st.caption(
            "Modelo reconstruido en este servidor por compatibilidad de versión "
            "(mismo dataset y semilla)."
        )
    st.caption(f"Modelo v{assets.metadata.get('model_version', '—')}")
    st.caption(DISCLAIMER)

navigation.run()
