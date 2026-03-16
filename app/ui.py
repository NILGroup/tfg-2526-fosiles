"""Interfaz principal de Streamlit: organiza el flujo de análisis (regla, segmentación
de trilobite y modos interactivos) y coordina la interacción con el backend."""

import sys
from pathlib import Path
import streamlit as st
from PIL import Image

# Añadir directorio raíz a sys.path para importar módulos
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from app.frontend.config import ANCHO_VISOR
from app.frontend.api_client import procesar_regla, segmentar_trilobite
from app.frontend.state import init_state, reset_state
from app.frontend.modes import render_medicion_mode, render_mask_mode
import app.frontend.utils as utils

# Configuración general de la página
utils.config_page(st)

# Inicializar las variables de estado de la aplicación
init_state()

# --- Layout Principal ---
col_izq, col_der = st.columns([1, 1])

# --- Columna izquierda ---
with col_izq:
    # Contenedor para mostrar la imagen
    contenedor_imagen = st.empty()

# --- Columna derecha: panel lateral ---
with col_der:
    # Título del panel lateral
    st.subheader("Controles")

    # Sección para subir la imagen
    image_file = st.file_uploader("Sube una foto", type=["jpg", "png"])

    # Lógica para resetear la aplicación si el usuario borra la imagen
    if image_file is None and st.session_state["step"] > 0:
        reset_state()
        st.rerun()

    # Sección para el modo interactivo (medición o máscaras)
    contenedor_controles_modo = st.container()

    # Botón para iniciar el análisis
    boton_analizar = False

    # Contenedor para mostrar información y mensajes de estado
    contenedor_info = st.empty()

    # Marcador de posición para la lista de mediciones
    contenedor_lista_medidas = st.container()

# --- Lógica de la Aplicación ---
if image_file:

    with contenedor_controles_modo:
        st.radio(
            "Modo interactivo",
            ["Medición", "Máscaras"],
            horizontal=True,
            key="modo_interactivo",
        )

    # Mostrar imagen original si no se ha empezado el análisis
    if st.session_state["step"] == 0:
        
        # Modo Medición: mostrar la imagen original y el botón de analizar
        if st.session_state["modo_interactivo"] == "Medición":
            with contenedor_controles_modo:
                boton_analizar = st.button("Analizar imagen", disabled=image_file is None)
            
            image = Image.open(image_file).convert("RGB")
            contenedor_imagen.image(image, caption="Imagen Original", width="stretch")

        # Modo Máscaras: mostrar la imagen original y el modo de generación de máscaras directamente
        else:
            # Sin paso 0 completado, mostramos la imagen normal y el modo
            st.session_state["img_medicion"] = Image.open(image_file).convert("RGB")
            # Guardamos los bytes de la imagen original
            st.session_state["img_orig_bytes"] = image_file.getvalue()
            # Mostramos el modo máscaras directamente
            render_mask_mode(
                st,
                image_file,
                contenedor_imagen,
                contenedor_info,
                contenedor_lista_medidas,
                ANCHO_VISOR,
            )

    # Si se ha hecho clic en "Analizar imagen", procesar la imagen en modo Medición
    if boton_analizar and st.session_state["modo_interactivo"] == "Medición":

        # Resetear variables
        st.session_state["clicks_temp"] = []
        st.session_state["mediciones"] = []
        st.session_state["img_regla_bytes"] = None
        st.session_state["escala_ref"] = None

        # --- PASO 1: REGLA ---
        with contenedor_info.spinner("Detectando regla y calibrando..."):
            try:
                # Llamada al backend para procesar la regla
                result = procesar_regla(image_file)
                if result.get("error"):
                    st.error(result["error"])
                else:
                    # Almacenamiento de resultados en el estado para su uso en pasos posteriores
                    st.session_state["ratio"] = result["ratio"]
                    st.session_state["escala_ref"] = result.get("escala_ref")
                    st.session_state["img_regla_bytes"] = result["img_bytes"]
                    st.session_state["step"] = 1

                    contenedor_info.success(
                        f"Regla detectada. Ratio: {result['ratio']:.2f} px/mm"
                    )
                    contenedor_imagen.image(
                        result["img"],
                        caption="Paso 1: Regla Detectada",
                        width="stretch",
                    )
            except Exception as exc:
                st.error(f"Error de conexión: {exc}")

# Si ya se ha segmentado la regla (PASO 1 completado)
if st.session_state["step"] >= 1:

    if st.session_state["step"] == 1:

        # --- PASO 2: TRILOBITE ---
        with contenedor_info.spinner("Segmentando trilobite..."):
            
            if not st.session_state["img_regla_bytes"]:
                st.error("No hay imagen de regla disponible para segmentar.")
            else:
                # Llamada al backend para segmentar el trilobite usando la imagen procesada de la regla
                result = segmentar_trilobite(image_file, st.session_state["img_regla_bytes"])
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.session_state["bbox"] = result["bbox"]
                    st.session_state["img_medicion"] = result["img"]
                    st.session_state["step"] = 2

                    contenedor_info.success("Trilobite segmentado con éxito.")
                    contenedor_imagen.image(
                        st.session_state["img_medicion"],
                        caption="Paso 2: Trilobite Segmentado",
                        width="stretch",
                    )

# --- Modos Interactivos ---
if st.session_state["step"] == 2 and st.session_state["img_medicion"]:
    if st.session_state["modo_interactivo"] == "Medición":
        render_medicion_mode(
            st,
            contenedor_imagen,
            contenedor_info,
            contenedor_lista_medidas,
            ANCHO_VISOR,
        )
    else:
        render_mask_mode(
            st,
            image_file,
            contenedor_imagen,
            contenedor_info,
            contenedor_lista_medidas,
            ANCHO_VISOR,
        )
