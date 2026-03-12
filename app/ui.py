import math
import sys
from pathlib import Path

import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

# Asegurar que el directorio raíz del proyecto esté en sys.path para importar módulos correctamente
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from app.frontend.api_client import procesar_regla, segmentar_trilobite
from app.frontend.config import ANCHO_VISOR
from app.frontend.rendering import build_viewer_image
from app.frontend.state import init_state, reset_state

st.set_page_config(layout="wide")
st.title("TFG Fósiles")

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
    
    # Botón para iniciar el análisis
    boton_analizar = False
    if image_file and st.session_state["step"] == 0:
        boton_analizar = st.button("Analizar imagen", disabled=image_file is None)
    
    # Contenedor para mostrar información y mensajes de estado
    contenedor_info = st.empty()

    # Marcador de posición para la lista de mediciones
    contenedor_lista_medidas = st.container()

# --- Lógica de la Aplicación ---
if image_file:

    # Mostrar imagen original si no se ha empezado el análisis
    if st.session_state["step"] == 0:
        image = Image.open(image_file).convert("RGB")
        contenedor_imagen.image(image, caption="Imagen Original", width="stretch")

    # Si se ha hecho clic en "Analizar imagen", procesar la imagen
    if boton_analizar:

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
            except Exception as e:
                st.error(f"Error de conexión: {e}")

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
                    st.session_state["img_final"] = result["img"]
                    st.session_state["step"] = 2

                    contenedor_info.success("Trilobite segmentado con éxito.")
                    contenedor_imagen.image(
                        st.session_state["img_final"],
                        caption="Paso 2: Trilobite Segmentado",
                        width="stretch",
                    )

# --- Modo Interactivo (Medición) ---
if st.session_state["step"] == 2 and st.session_state["img_final"]:
    
    original = st.session_state["img_final"]
    img_final_visor, ratio_escala, _ = build_viewer_image(
        original,
        st.session_state["mediciones"],
        st.session_state["clicks_temp"],
        ANCHO_VISOR,
        st.session_state["ratio"],
        st.session_state["escala_ref"],
    )

    # Renderizar componente interactivo
    contenedor_info.info(
        """
        **Modo Medición:**
        1. Haz clic en **dos puntos** de la imagen para medir la distancia entre ellos.
        2. En la tabla, haz **doble clic** en la etiqueta para editarla.
        3. Para **borrar** una medida, selecciona la fila con el botón situado a su izquierda y haz clic en la papelera.
        4. Se muestra una **escala de 1 mm entre dos líneas** en la imagen para referencia visual.
        """
    )
    with contenedor_imagen:
        value = streamlit_image_coordinates(
            img_final_visor,
            key=f"canvas_{st.session_state['widget_key']}",
            width=ANCHO_VISOR,
        )

    # Capturar lógica de clic
    if value:
        point = (value["x"], value["y"])
        # Evitar duplicados por refresco
        if not st.session_state["clicks_temp"] or st.session_state["clicks_temp"][-1] != point:
            st.session_state["clicks_temp"].append(point)

            # Si ya hay dos puntos, calcular la distancia y guardar la medida
            if len(st.session_state["clicks_temp"]) == 2:
                p1_visor = st.session_state["clicks_temp"][0]
                p2_visor = st.session_state["clicks_temp"][1]
                
                # Calcular distancia en PIXELES DEL VISOR
                dist_px_visor = math.dist(p1_visor, p2_visor)
                
                # Convertir a PIXELES REALES y luego a MM
                dist_px_real = dist_px_visor / ratio_escala
                dist_mm = dist_px_real / st.session_state["ratio"]
                
                # Generar etiqueta automática
                num_medida = len(st.session_state["mediciones"]) + 1
                etiqueta = f"Medida {num_medida}"
                
                # Guardar en coordenadas REALES
                p1_real = (p1_visor[0] / ratio_escala, p1_visor[1] / ratio_escala)
                p2_real = (p2_visor[0] / ratio_escala, p2_visor[1] / ratio_escala)

                st.session_state["mediciones"].append({
                    "p1": p1_real,
                    "p2": p2_real,
                    "label": etiqueta,
                    "dist_mm": dist_mm
                })
                
                # Limpiar temporales y reiniciar key para el siguiente par
                st.session_state["clicks_temp"] = [] 
                st.session_state["widget_key"] += 1 

            st.rerun()

    # Interfaz lateral para gestionar las medidas (panel lateral derecho)
    with contenedor_lista_medidas:
        
        # Lista de mediciones guardadas
        if st.session_state["mediciones"]:

            # Lista de diccionarios
            data_for_table = []
            for i, m in enumerate(st.session_state["mediciones"]):
                data_for_table.append({
                    "Etiqueta": m["label"],
                    "Valor (mm)": round(m["dist_mm"], 2),
                    "ID": i # Guardar índice para saber cuál borrar/editar
                })

            # Editor de datos
            edited_df = st.data_editor(
                data_for_table,
                column_config={
                    "ID": None, # Ocultar la columna ID
                    "Etiqueta": st.column_config.TextColumn(
                        "Etiqueta",
                        help="Haz doble clic para editar el nombre",
                        required=True
                    ),
                    "Valor (mm)": st.column_config.NumberColumn(
                        "Valor (mm)",
                        format="%.2f",
                        disabled=True # No permitir editar el valor numérico
                    )
                },
                disabled=["Valor (mm)"], # Asegurar que solo la etiqueta es editable
                hide_index=True,
                num_rows="dynamic", # Permite borrar filas seleccionándolas y pulsando Supr
                key="editor_medidas"
            )

            # SINCRONIZAR CAMBIOS (Detectar ediciones o borrados en la tabla)
            
            # Detectar filas borradas
            if len(edited_df) < len(st.session_state["mediciones"]):
                # Reconstruimos la lista de mediciones basándonos en los IDs que quedan en la tabla
                ids_restantes = [row["ID"] for row in edited_df]
                nuevas_mediciones = [st.session_state["mediciones"][i] for i in ids_restantes]
                st.session_state["mediciones"] = nuevas_mediciones
                st.rerun()

            # Detectar cambios de nombre (Etiqueta)
            elif len(edited_df) == len(st.session_state["mediciones"]):
                cambios = False
                for index, row in enumerate(edited_df):
                    original_idx = row["ID"]
                    # Si el orden ha cambiado o el texto ha cambiado
                    if st.session_state["mediciones"][original_idx]["label"] != row["Etiqueta"]:
                        st.session_state["mediciones"][original_idx]["label"] = row["Etiqueta"]
                        cambios = True
                
                if cambios:
                    st.rerun()

            # Botón para borrar todo
            if st.button("Borrar todas", type="primary"):
                st.session_state["mediciones"] = []
                st.rerun()
