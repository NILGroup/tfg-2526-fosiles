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
    "modo_interactivo": "Medición",
    # "mascaras_candidatas": [],
    # "mascara_seleccionada_id": None,
    # "tipo_prompt_mascara": "Positivo",
    # "prompts_positivos": [],
    # "prompts_negativos": [],
    "ultimo_click_mascara": None,
    # "ultimo_click_mascara_real": None,
    "mask_widget_key": 0,
    # "auto_mascaras_intentadas": False,
    # "modo_click_mascara": "Mixto (recomendado)",
    # "historial_estado_partes": [],
    "img_orig_bytes": None, # Imagen original en bytes
    "mascaras_generadas": [], # Máscaras generadas por punto, con su info (id, x, y, img, img_bytes)
    "mask_table_selection": None, # Estado de la selección en la tabla de máscaras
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
