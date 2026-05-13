"""Interfaz principal de Streamlit: organiza el flujo de análisis (regla, segmentación
de trilobite y modos interactivos) y coordina la interacción con el backend."""

import sys
from pathlib import Path
import streamlit as st
from PIL import Image

from io import BytesIO
import numpy as np

# Añadir directorio raíz a sys.path para importar módulos
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from app.frontend.config import ANCHO_VISOR
from app.frontend.api_client import procesar_regla, segmentar_trilobite
from app.frontend.state import init_state, reset_state, save_state, load_state
from app.frontend.modes import render_medicion_mode, render_mask_mode
from app.frontend.rendering import create_default_viewer_image
import app.frontend.utils as utils


# Configuración general de la página
utils.config_page(st)

# Inicializar las variables de estado de la aplicación
init_state()

# --- Layout Principal ---
col_izq, col_der = st.columns([1, 1])

# --- Columna izquierda ---
with col_izq:
    # Sección para subir la imagen
    image_file = st.file_uploader("Sube una imagen", label_visibility="collapsed", type=["jpg", "png"])

    # --- Sección de imágenes de prueba sugeridas ---
    class ArchivoSubidoSimulado(BytesIO):
        """Simula el comportamiento del objeto devuelto por st.file_uploader"""
        def __init__(self, ruta_archivo, nombre):
            with open(ruta_archivo, "rb") as f:
                self._bytes = f.read()
            super().__init__(self._bytes)
            self.name = nombre
            self.type = "image/png" if ruta_archivo.lower().endswith(".png") else "image/jpeg"

        def getvalue(self):
            return self._bytes

    with st.expander("Selecciona una imagen de prueba", expanded=False):
        scol1, scol2, scol3 = st.columns(3)
        
        path_ejemplo_1 = str(project_root / "app" / "examples" / "q51-2832.jpg")
        path_ejemplo_2 = str(project_root / "app" / "examples" / "q143-27-1.jpg")
        path_ejemplo_3 = str(project_root / "app" / "examples" / "qm33[q5m]-1121.jpg")
        
        with scol1:
            try:
                st.image(Image.open(path_ejemplo_1), width="stretch")
            except Exception: pass
            if st.button("Probar trilobites 1", key="btn_ex1", width="stretch"):
                st.session_state["ejemplo_activo"] = path_ejemplo_1
                
        with scol2:
            try:
                st.image(Image.open(path_ejemplo_2), width="stretch")
            except Exception: pass
            if st.button("Probar trilobites 2", key="btn_ex2", width="stretch"):
                st.session_state["ejemplo_activo"] = path_ejemplo_2
                
        with scol3:
            try:
                st.image(Image.open(path_ejemplo_3), width="stretch")
            except Exception: pass
            if st.button("Probar trilobites 3", key="btn_ex3", width="stretch"):
                st.session_state["ejemplo_activo"] = path_ejemplo_3

    if image_file is None and st.session_state.get("ejemplo_activo"):
        import os
        ruta = st.session_state["ejemplo_activo"]
        if os.path.exists(ruta):
            image_file = ArchivoSubidoSimulado(ruta, os.path.basename(ruta))

    # Lógica para resetear la aplicación si el usuario borra la imagen
    if image_file is None and st.session_state["step"] > 0:
        if "ejemplo_activo" in st.session_state:
            del st.session_state["ejemplo_activo"]
        reset_state()
        st.rerun()

    # Contenedor para mostrar la imagen
    contenedor_imagen = st.container()
    # Contenedor para mostrar metadatos decodificados del nombre de archivo
    contenedor_metadatos = st.container()

# --- Columna derecha: panel lateral ---
with col_der:

    # Contenedor para mensaje de bienvenida
    contenedor_inicial = st.container()
    if st.session_state["step"] == 0:
        with contenedor_inicial.container():
            st.info(
                """
                **Bienvenido/a.** Esta aplicación está diseñada para apoyar el trabajo de **morfometría en fósiles**.

                Permite medir el trilobites de forma automática a partir de una foto que incluya una regla visible.
                Además, incluye herramientas interactivas para ajustar manualmente las mediciones o segmentar regiones 
                anatómicas específicas, con el objetivo de obtener datos reproducibles y de alta calidad, además de ahorrar esfuerzo manual.
                """
            )

            with st.expander("Guía rápida para empezar", expanded=False):
                st.markdown(
                    """
                    1. Sube una imagen del ejemplar que incluya una **regla visible**.
                    2. Pulsa el botón **Iniciar análisis** para calibrar automáticamente la escala (px/mm).
                    3. Interactúa con la imagen:
                        - **Modo Medición**: medir distancias puntuales y etiquetarlas.
                        - **Modo Máscaras**: segmentar regiones anatómicas y obtener ancho/alto automáticos.
                    """
                )

    # Sección para el modo interactivo (medición o máscaras)
    contenedor_controles_modo = st.container()

    # Botón para iniciar el análisis
    boton_analizar = False

    # Contenedor para mostrar información y mensajes de estado
    contenedor_info = st.container()

    # Marcador de posición para la lista de mediciones
    contenedor_lista_medidas = st.container()

# --- Lógica de la Aplicación ---
if image_file is None:
    placeholder = create_default_viewer_image(ANCHO_VISOR)
    contenedor_imagen.image(placeholder, width="stretch")

if image_file:
    utils.mostrar_metadatos_archivo(st, contenedor_metadatos, image_file.name)

    image_bytes = image_file.getvalue()
    upload_sig = (image_file.name, image_file.type, len(image_bytes))

    # Si cambia la imagen subida, se reinicia el estado para evitar mezclar resultados.
    if st.session_state.get("uploaded_file_sig") != upload_sig:
        reset_state()
        st.session_state.pop("analysis_feedback_once", None)
        st.session_state["uploaded_file_sig"] = upload_sig
        st.session_state["img_orig_bytes"] = image_bytes

        # Intentar cargar anotaciones previas automáticamente
        estado_previo = load_state(image_file.name)
        if estado_previo:
            for key, value in estado_previo.items():
                st.session_state[key] = value
            # Reconstruir img_medicion si no se pudo restaurar desde las máscaras
            if st.session_state.get("img_medicion") is None and st.session_state.get("mask_trilobite_bytes"):
                from io import BytesIO
                import numpy as np
                img_orig = Image.open(BytesIO(image_bytes)).convert("RGB")
                mask = Image.open(BytesIO(st.session_state["mask_trilobite_bytes"])).convert("L")
                img_np = np.array(img_orig)
                mask_np = np.array(mask)
                overlay = img_np.copy()
                overlay[mask_np > 0] = (
                    overlay[mask_np > 0] * 0.6 + np.array([0, 255, 0]) * 0.4
                ).astype(np.uint8)
                st.session_state["img_medicion"] = Image.fromarray(overlay)
            st.session_state["step"] = 2
            st.rerun()

    if st.session_state["step"] == 0:
        with contenedor_controles_modo:
            boton_analizar = st.button("Iniciar análisis", disabled=image_file is None)

        image = Image.open(image_file).convert("RGB")
        contenedor_imagen.image(image, width="stretch")

    if boton_analizar:
        # Reiniciar variables de estado
        st.session_state["clicks_temp"] = []
        st.session_state["mediciones"] = []
        st.session_state["img_regla_bytes"] = None
        st.session_state["escala_ref"] = None
        st.session_state["bbox"] = None
        st.session_state["mask_trilobite_bytes"] = None
        st.session_state["mascaras_generadas"] = []
        st.session_state["mask_prompts_positivos"] = []
        st.session_state["mask_prompts_negativos"] = []
        st.session_state["mask_box_clicks"] = []
        st.session_state["ultimo_click_mascara"] = None
        st.session_state.pop("analysis_feedback_once", None)
        if "mask_table_selection" in st.session_state:
            del st.session_state["mask_table_selection"]

        barra_progreso = contenedor_info.progress(
            0,
            text="Preparando análisis...",
        )

        try:
            # --- PASO 1: Procesar la regla y calibrar ---
            barra_progreso.progress(
                20,
                text="Paso 1/2: detectando regla y calibrando escala...",
            )
            # Llamada al backend para procesar la regla y obtener el ratio px/mm
            result_regla = procesar_regla(image_file)

            if result_regla.get("error"):
                barra_progreso.empty()
                st.error(result_regla["error"])
            else:
                # Almacenar resultados de la regla en el estado
                st.session_state["ratio"] = result_regla["ratio"]
                st.session_state["escala_ref"] = result_regla.get("escala_ref")
                st.session_state["img_regla_bytes"] = result_regla["img_bytes"]

                barra_progreso.progress(
                    55,
                    text=f"Paso 1/2 completado: escala calibrada ({result_regla['ratio']:.2f} px/mm)",
                )

                # --- PASO 2: Segmentar el trilobites ---
                barra_progreso.progress(
                    70,
                    text="Paso 2/2: segmentando trilobites y calculando medidas...",
                )
                # Llamada al backend para segmentar el trilobites y calcular ancho y alto automáticamente
                result_trilo = segmentar_trilobite(
                    image_file,
                    st.session_state["img_orig_bytes"],
                    st.session_state["ratio"],
                )

                if result_trilo.get("error"):
                    barra_progreso.empty()
                    st.error(result_trilo["error"])
                else:
                    # Almacenar resultados de la segmentación en el estado
                    bbox = result_trilo["bbox"]
                    st.session_state["bbox"] = bbox
                    st.session_state["img_medicion"] = result_trilo["img"]
                    st.session_state["mask_trilobite_bytes"] = result_trilo["mask_bytes"]
                    st.session_state["step"] = 2

                    # Dibujar las líneas de medición automática en la zona más ancha/alta de la máscara
                    linea_ancho = bbox.get("linea_ancho", {})
                    linea_alto = bbox.get("linea_alto", {})

                    mediciones = []
                    if linea_alto.get("p1") and linea_alto.get("p2"):
                        mediciones.append({
                            "p1": tuple(linea_alto["p1"]),
                            "p2": tuple(linea_alto["p2"]),
                            "label": "Alto",
                            "dist_mm": bbox["alto_mm"],
                        })
                    if linea_ancho.get("p1") and linea_ancho.get("p2"):
                        mediciones.append({
                            "p1": tuple(linea_ancho["p1"]),
                            "p2": tuple(linea_ancho["p2"]),
                            "label": "Ancho",
                            "dist_mm": bbox["ancho_mm"],
                        })
                    st.session_state["mediciones"] = mediciones

                    # Agregar la máscara del trilobite completo a la lista
                    medidas_trilo = None
                    if linea_ancho.get("p1") and linea_alto.get("p1"):
                        medidas_trilo = {
                            "ancho_mm": bbox["ancho_mm"],
                            "alto_mm": bbox["alto_mm"],
                            "area_mm2": bbox.get("area_mm2"),
                            "perimetro_mm": bbox.get("perimetro_mm"),
                            "linea_ancho": linea_ancho,
                            "linea_alto": linea_alto,
                        }

                    st.session_state["mascaras_generadas"] = [
                        {
                            "id": 1,
                            "label": "Trilobites",
                            "n_pos": 0,
                            "n_neg": 0,
                            "img": result_trilo["img"],
                            "img_bytes": result_trilo["img_bytes"],
                            "mask_bytes": result_trilo["mask_bytes"],
                            "medidas": medidas_trilo,
                        }
                    ]

                    barra_progreso.progress(
                        100,
                        text="Análisis completado. Cargando modo interactivo...",
                    )
                    st.session_state["analysis_feedback_once"] = (
                        """**Análisis inicial completado**: escala y medidas iniciales
                        (alto y ancho) calculadas automáticamente."""
                    )

                    st.rerun()
        except Exception as exc:
            barra_progreso.empty()
            st.error(f"Error de conexión: {exc}")

# --- PASO 3: Modos interactivos ---
    if st.session_state["step"] == 2:
        if st.session_state.get("analysis_feedback_once"):
            contenedor_info.success(st.session_state["analysis_feedback_once"])
            del st.session_state["analysis_feedback_once"]

        with contenedor_controles_modo:
            st.radio(
                "Modo interactivo",
                ["Medición", "Máscaras"],
                horizontal=True,
                key="modo_interactivo",
            )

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

        # --- Autoguardado de anotaciones en disco local ---
        save_state(image_file.name, st.session_state)
