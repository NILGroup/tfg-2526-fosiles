"""Gestión del estado de sesión de Streamlit: define valores por defecto e
inicialización/reinicio de variables compartidas entre modos de la interfaz."""

from copy import deepcopy
import streamlit as st
from pathlib import Path
import re
import json
import base64
from io import BytesIO
from PIL import Image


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
    "ultimo_click_medicion": None, # Último click procesado en modo medición
    "escala_ref": None, # Escala de referencia para visualización
    # --- Modo máscaras ---
    "fuerza_mostrar_indice": None,
    "mask_table_selection": None, # Estado de la selección en la tabla de máscaras
    "mascaras_generadas": [], # Máscaras generadas
    "mask_tab_activa": "Puntos",    # Pestaña activa en modo máscaras (Puntos | Caja)
    "mask_prompt_subtipo": "Interior", # Sub-tipo de punto (Interior | Exterior)
    "mask_prompt_tipo": "Interior", # Tipo efectivo derivado de tab + subtipo
    "mask_prompts_positivos": [],
    "mask_prompts_negativos": [],
    "mask_prompt_canvas_key": 0, # Key de reinicio del canvas de prompts (modo máscaras)
    "mask_box_clicks": [], # Clicks temporales para definir una caja (máx 2)
    "mask_box_canvas": None, # Caja dibujada con arrastre en el canvas
    "mask_widget_key": 0, # Clave para forzar actualización de componentes
    "ultimo_click_mascara": None, # Último click/prompt hecho por el usuario
    "mask_solo_contorno": False, # Si True, pinta solo el contorno de las máscaras
    # --- Segmentación automática de partes ---
    "auto_partes_resultado": None, # Resultado de segmentar_partes_automatico()
    "auto_partes_vista": "Cefalón / Tórax / Pigidio", # Clasificación activa en el overlay
}

# Ruta para guardar las anotaciones (en formato JSON) asociadas a cada imagen procesada
_ANNOTATIONS_DIR = Path(__file__).resolve().parent.parent / "saves"
_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)


def init_state() -> None:
    """Inicializa el estado de la aplicación con valores predeterminados si no existen."""
    for key, value in _DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = deepcopy(value)


def reset_state() -> None:
    """Reinicia el estado de la aplicación a los valores predeterminados."""
    for key, value in _DEFAULT_STATE.items():
        st.session_state[key] = deepcopy(value)


def serializar_estado(session_state) -> dict:
    """Serializa el estado relevante de la sesión a un dict JSON-compatible."""
    datos = {}

    # Ratio y escala
    datos["ratio"] = session_state.get("ratio")
    datos["escala_ref"] = session_state.get("escala_ref")

    # Bbox del trilobite
    datos["bbox"] = session_state.get("bbox")

    # Mediciones manuales
    mediciones = session_state.get("mediciones", [])
    datos["mediciones"] = [
        {
            "p1": list(m["p1"]),
            "p2": list(m["p2"]),
            "label": m["label"],
            "dist_mm": m["dist_mm"],
        }
        for m in mediciones
    ]

    # Máscaras generadas (sin PIL Images, con bytes en base64)
    mascaras = session_state.get("mascaras_generadas", [])
    datos["mascaras"] = []
    for m in mascaras:
        entrada = {
            "id": m.get("id"),
            "label": m.get("label"),
            "n_pos": m.get("n_pos", 0),
            "n_neg": m.get("n_neg", 0),
            "medidas": m.get("medidas"),
        }
        if m.get("contorno"):
            entrada["contorno"] = [[int(p[0]), int(p[1])] for p in m["contorno"]]
        if m.get("box"):
            entrada["box"] = m["box"]
        if m.get("mask_bytes"):
            entrada["mask_b64"] = base64.b64encode(m["mask_bytes"]).decode("utf-8")
        if m.get("img_bytes"):
            entrada["img_b64"] = base64.b64encode(m["img_bytes"]).decode("utf-8")
        datos["mascaras"].append(entrada)

    # Máscara del trilobite completo e imagen de regla
    if session_state.get("mask_trilobite_bytes"):
        datos["mask_trilobite_b64"] = base64.b64encode(
            session_state["mask_trilobite_bytes"]
        ).decode("utf-8")
    if session_state.get("img_regla_bytes"):
        datos["img_regla_b64"] = base64.b64encode(
            session_state["img_regla_bytes"]
        ).decode("utf-8")

    # Índices de las máscaras automáticas para poder reconstruir el overlay al recargar
    if session_state.get("auto_partes_indices_long") is not None:
        datos["auto_partes_indices_long"] = session_state["auto_partes_indices_long"]
    if session_state.get("auto_partes_indices_trans") is not None:
        datos["auto_partes_indices_trans"] = session_state["auto_partes_indices_trans"]

    return datos


def deserializar_estado(datos: dict) -> dict:
    """Convierte un dict JSON en valores listos para restaurar en session_state."""
    estado = {}

    estado["ratio"] = datos.get("ratio")
    estado["escala_ref"] = datos.get("escala_ref")
    estado["bbox"] = datos.get("bbox")

    # Mediciones
    estado["mediciones"] = [
        {
            "p1": tuple(m["p1"]),
            "p2": tuple(m["p2"]),
            "label": m["label"],
            "dist_mm": m["dist_mm"],
        }
        for m in datos.get("mediciones", [])
    ]

    # Máscaras
    mascaras = []
    for m in datos.get("mascaras", []):
        entrada = {
            "id": m.get("id"),
            "label": m.get("label"),
            "n_pos": m.get("n_pos", 0),
            "n_neg": m.get("n_neg", 0),
            "medidas": m.get("medidas"),
        }
        if m.get("contorno"):
            entrada["contorno"] = [tuple(p) for p in m["contorno"]]
        if m.get("box"):
            entrada["box"] = m["box"]

        if m.get("img_b64"):
            img_bytes = base64.b64decode(m["img_b64"])
            entrada["img_bytes"] = img_bytes
            entrada["img"] = Image.open(BytesIO(img_bytes)).convert("RGB")
        else:
            entrada["img_bytes"] = None
            entrada["img"] = None

        if m.get("mask_b64"):
            entrada["mask_bytes"] = base64.b64decode(m["mask_b64"])
        else:
            entrada["mask_bytes"] = None

        mascaras.append(entrada)
    estado["mascaras_generadas"] = mascaras

    # Máscara trilobite e imagen regla
    if datos.get("mask_trilobite_b64"):
        estado["mask_trilobite_bytes"] = base64.b64decode(datos["mask_trilobite_b64"])
    if datos.get("img_regla_b64"):
        estado["img_regla_bytes"] = base64.b64decode(datos["img_regla_b64"])

    # Imagen de medición (reconstruir desde la primera máscara si existe)
    if mascaras and mascaras[0].get("img"):
        estado["img_medicion"] = mascaras[0]["img"]

    # Reconstruir auto_partes_resultado y sus índices
    _LABELS_LONG  = {"Cefalón", "Tórax", "Pigidio"}
    _LABELS_TRANS = {"Lóbulo pleural derecho", "Lóbulo axial", "Lóbulo pleural izquierdo"}

    long_idx  = datos.get("auto_partes_indices_long")
    trans_idx = datos.get("auto_partes_indices_trans")

    # Fallback para JSONs guardados antes de incluir los índices: detectar por etiqueta
    if long_idx is None or trans_idx is None:
        long_idx  = [i for i, m in enumerate(mascaras) if m.get("label") in _LABELS_LONG]
        trans_idx = [i for i, m in enumerate(mascaras) if m.get("label") in _LABELS_TRANS]

    if long_idx or trans_idx:
        estado["auto_partes_indices_long"]  = long_idx
        estado["auto_partes_indices_trans"] = trans_idx

        def _reconstruir_grupo(indices):
            return [
                {
                    "label":      mascaras[i].get("label"),
                    "box":        mascaras[i].get("box"),
                    "score":      1.0,
                    "medidas":    mascaras[i].get("medidas"),
                    "img":        mascaras[i].get("img"),
                    "img_bytes":  mascaras[i].get("img_bytes"),
                    "mask_bytes": mascaras[i].get("mask_bytes"),
                }
                for i in indices if 0 <= i < len(mascaras)
            ]

        estado["auto_partes_resultado"] = {
            "resultados_long":  _reconstruir_grupo(long_idx),
            "resultados_trans": _reconstruir_grupo(trans_idx),
        }

    return estado


def _state_path(nombre_imagen: str) -> Path:
    """Genera una ruta segura para el archivo de estado asociado a una imagen dada."""
    nombre_seguro = re.sub(r'[^\w\-.]', '_', nombre_imagen)
    return _ANNOTATIONS_DIR / (Path(nombre_seguro).stem + ".json")


def save_state(nombre_imagen: str, session_state) -> None:
    """Guarda el estado de la sesión asociado a una imagen en un archivo JSON."""
    datos = serializar_estado(session_state)
    datos["nombre_imagen"] = nombre_imagen
    ruta = _state_path(nombre_imagen)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)


def load_state(nombre_imagen: str):
    """Carga el estado de la sesión asociado a una imagen desde un archivo JSON, o devuelve None si no existe."""
    ruta = _state_path(nombre_imagen)
    if not ruta.exists():
        return None
    with open(ruta, "r", encoding="utf-8") as f:
        datos = json.load(f)
    return deserializar_estado(datos)