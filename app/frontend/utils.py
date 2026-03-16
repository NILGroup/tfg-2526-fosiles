"""Utilidades del frontend para configurar la página y calcular parámetros
de interfaz adaptativos como el ancho del visor."""

import importlib

try:
    _streamlit_js_eval_module = importlib.import_module("streamlit_js_eval")
    streamlit_js_eval = getattr(_streamlit_js_eval_module, "streamlit_js_eval", None)
except Exception:
    streamlit_js_eval = None

def config_page(st):
    """Configuración inicial de la página de Streamlit con diseño, título e ícono."""
    st.set_page_config(
    layout="wide",
    page_title="TFG Fósiles",
    page_icon="🦖"
    )
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 0.8rem;
            padding-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("TFG Fósiles")

def get_ancho_visor_dinamico(st, default_width: int) -> int:
    """Calcula un ancho de visor responsivo y estable para esta sesión."""
    cached = st.session_state.get("ancho_visor_dinamico")

    if streamlit_js_eval is not None:
        viewport = streamlit_js_eval(js_expressions="window.innerWidth", key="viewport_width")
        if isinstance(viewport, (int, float)):
            # La imagen se pinta en la columna izquierda (~50%), restando márgenes.
            estimated = int(viewport * 0.47)
            responsive = max(360, min(1200, estimated))
            st.session_state["ancho_visor_dinamico"] = responsive
            return responsive

    return int(cached) if isinstance(cached, int) else int(default_width)