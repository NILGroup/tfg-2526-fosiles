"""Gestión del estado de sesión de Streamlit: define valores por defecto e
inicialización/reinicio de variables compartidas entre modos de la interfaz."""

from copy import deepcopy
import streamlit as st


_DEFAULT_STATE = {
    "step": 0,
    "modo_interactivo": "Medición",
    "uploaded_file_sig": None,
    "img_orig_bytes": None, # Imagen original en bytes
    "ancho_visor_dinamico": None, # Ancho de visor calculado dinámicamente
    # --- Modo medición ---
    "ratio": None, # Ratio px/mm calculado
    "img_medicion": None, # Imagen que se muestra en el modo medición
    "img_regla_bytes": None, # Imagen de la regla detectada en bytes
    "bbox": None, # Bounding box del trilobite segmentado
    "mask_trilobite_bytes": None, # Máscara binaria del trilobite completo
    "mediciones": [], # Lista de mediciones realizadas
    "clicks_temp": [], # Clicks temporales para la medición en curso
    "widget_key": 0, # Clave para forzar actualización de componentes
    "escala_ref": None, # Escala de referencia para visualización
    # --- Modo máscaras ---
    "fuerza_mostrar_indice": None,
    "mask_table_selection": None, # Estado de la selección en la tabla de máscaras
    "mascaras_generadas": [], # Máscaras generadas
    "mask_prompt_tipo": "Positivo", # Tipo de prompt (positivo, negativo o caja)
    "mask_prompts_positivos": [],
    "mask_prompts_negativos": [],
    "mask_box_clicks": [], # Clicks temporales para definir una caja (máx 2)
    "mask_box_canvas": None, # Caja dibujada con arrastre en el canvas
    "mask_widget_key": 0, # Clave para forzar actualización de componentes
    "ultimo_click_mascara": None, # Último click/prompt hecho por el usuario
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
