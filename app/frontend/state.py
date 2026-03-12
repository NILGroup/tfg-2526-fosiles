from copy import deepcopy
import streamlit as st


_DEFAULT_STATE = {
    "step": 0,
    "ratio": None,
    "img_final": None,
    "mediciones": [],
    "clicks_temp": [],
    "widget_key": 0,
    "img_regla_bytes": None,
    "bbox": None,
    "escala_ref": None,
}


def init_state() -> None:
    """Inicializa el estado de la aplicación con valores predeterminados si no existen."""
    for key, value in _DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = deepcopy(value)


def reset_state() -> None:
    """Reinicia el estado de la aplicación a los valores predeterminados."""
    for key, value in _DEFAULT_STATE.items():
        st.session_state[key] = deepcopy(value)
