from streamlit_image_coordinates import streamlit_image_coordinates
import math

from app.frontend.config import ANCHO_VISOR
from app.frontend.rendering import (
    # build_mask_candidates_viewer_image,
    # build_mask_viewer_image,
    build_viewer_image
)
from app.frontend.api_client import segmentar_punto

def render_medicion_mode(st, contenedor_imagen, contenedor_info, contenedor_lista_medidas) -> None:
    """Interfaz para el modo de medición."""

    original = st.session_state["img_final"]
    img_final_visor, ratio_escala, _ = build_viewer_image(
        original,
        st.session_state["mediciones"],
        st.session_state["clicks_temp"],
        ANCHO_VISOR,
        st.session_state["ratio"],
        st.session_state["escala_ref"],
    )

    # Instrucciones para el usuario
    contenedor_info.info(
        """
        **Modo Medición:**
        1. Haz clic en **dos puntos** de la imagen para medir la distancia entre ellos.
        2. En la tabla, haz **doble clic** en la etiqueta para editarla.
        3. Para **borrar** una medida, selecciona la fila con el botón situado a su izquierda y haz clic en la papelera.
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

                st.session_state["mediciones"].append(
                    {
                        "p1": p1_real,
                        "p2": p2_real,
                        "label": etiqueta,
                        "dist_mm": dist_mm,
                    }
                )

                # Limpiar temporales y reiniciar key para el siguiente par
                st.session_state["clicks_temp"] = []
                st.session_state["widget_key"] += 1

            st.rerun()

    # Interfaz lateral para gestionar las medidas (panel lateral derecho)
    with contenedor_lista_medidas:

        # Lista de mediciones guardadas
        if st.session_state["mediciones"]:

            # Lista de deccionarios
            data_for_table = []
            for i, medida in enumerate(st.session_state["mediciones"]):
                data_for_table.append(
                    {
                        "Etiqueta": medida["label"],
                        "Valor (mm)": round(medida["dist_mm"], 2),
                        "ID": i, # Guardar índice para saber cuál borrar/editar
                    }
                )

            # Editor de datos
            edited_df = st.data_editor(
                data_for_table,
                column_config={
                    "ID": None, # Ocultar la columna ID
                    "Etiqueta": st.column_config.TextColumn(
                        "Etiqueta",
                        help="Haz doble clic para editar el nombre",
                        required=True,
                    ),
                    "Valor (mm)": st.column_config.NumberColumn(
                        "Valor (mm)",
                        format="%.2f",
                        disabled=True, # No permitir editar el valor numérico
                    ),
                },
                disabled=["Valor (mm)"], # Asegurar que solo la etiqueta es editable
                hide_index=True,
                num_rows="dynamic",
                key="editor_medidas", # Permite borrar filas seleccionándolas y pulsando supr
            )

            # SINCRONIZAR CAMBIOS (Detectar ediciones o borrados en la tabla)

            # Detectar filas borradas
            if len(edited_df) < len(st.session_state["mediciones"]):
                # Reconstruimos la lista de mediciones basándonos en los IDs que quedan en la tabla
                ids_restantes = [row["ID"] for row in edited_df]
                st.session_state["mediciones"] = [st.session_state["mediciones"][i] for i in ids_restantes]
                st.rerun()

            # Detectar cambios de nombre (Etiqueta)
            elif len(edited_df) == len(st.session_state["mediciones"]):
                cambios = False
                for row in edited_df:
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

from PIL import Image

def render_mask_mode(st, image_file, contenedor_imagen, contenedor_info, contenedor_lista_medidas) -> None:
    """Interfaz para el modo de máscara generada por un clic."""

    # Recuperar la selección de la tabla antes de dibujar la imagen
    seleccion_indice = -1
    
    # Si se acaba de generar una máscara, se muestra
    if st.session_state.get("fuerza_mostrar_indice") is not None:
        seleccion_indice = st.session_state["fuerza_mostrar_indice"]
        # Limpiamos el flag para que las siguientes interacciones usen la selección normal
        del st.session_state["fuerza_mostrar_indice"]

    # Si no, se lee la selección de la tabla (si existe)
    elif "mask_table_selection" in st.session_state:
        df_selection = st.session_state["mask_table_selection"]
        if isinstance(df_selection, dict) and "selection" in df_selection:
            filas_seleccionadas = df_selection["selection"].get("rows", [])
            if filas_seleccionadas:
                seleccion_indice = filas_seleccionadas[0] # Solo permitimos una (single-row)

    # Elegir qué imagen usar como base según la selección
    if seleccion_indice >= 0 and st.session_state.get("mascaras_generadas"):
        # Coger la imagen de la máscara seleccionada en la tabla
        base_img = st.session_state["mascaras_generadas"][seleccion_indice]["img"].convert("RGB")
    else:
        # Si no hay ninguna seleccionada (o la lista está vacía), usar la imagen original
        image_file.seek(0)
        base_img = Image.open(image_file).convert("RGB")
        
    w_original, h_original = base_img.size
    ratio_escala = ANCHO_VISOR / w_original
    alto_visor = int(h_original * ratio_escala)

    img_visor = base_img.resize((ANCHO_VISOR, alto_visor)).convert("RGB")

    contenedor_info.info(
        """
        **Modo Máscaras por Punto:**
        1. Haz clic en **un punto** de la imagen para segmentar una nueva área.
        2. Selecciona una fila en la tabla para visualizar la máscara correspondiente.
        """
    )

    with contenedor_imagen:
        value = streamlit_image_coordinates(
            img_visor,
            key=f"mask_canvas_{st.session_state['mask_widget_key']}",
            width=ANCHO_VISOR,
        )

    # Capturar lógica de clic
    if value:
        point_visor = (value["x"], value["y"])
        if st.session_state["ultimo_click_mascara"] != point_visor:
            st.session_state["ultimo_click_mascara"] = point_visor
            
            # Convertir a reales
            point_real = (point_visor[0] / ratio_escala, point_visor[1] / ratio_escala)

            with contenedor_info.spinner("Generando máscara..."):
                result = segmentar_punto(
                    image_file=image_file,
                    img_bytes=st.session_state["img_orig_bytes"],
                    x=point_real[0],
                    y=point_real[1]
                )

                if result.get("error"):
                    st.error(result["error"])
                else:
                    if "mascaras_generadas" not in st.session_state:
                        st.session_state["mascaras_generadas"] = []
                    
                    st.session_state["mascaras_generadas"].append({
                        "id": len(st.session_state["mascaras_generadas"]) + 1,
                        "x": round(point_real[0], 2),
                        "y": round(point_real[1], 2),
                        "img": result["img"],
                        "img_bytes": result["img_bytes"]
                    })
                    st.session_state["mask_widget_key"] += 1

                    # Flag para forzar la visualización sin intentar escribir en widgets controlados
                    st.session_state["fuerza_mostrar_indice"] = len(st.session_state["mascaras_generadas"]) - 1

                    st.rerun()

    # Tabla con las máscaras generadas
    with contenedor_lista_medidas:
        if st.session_state.get("mascaras_generadas"):
            data_for_table = []
            for m in st.session_state["mascaras_generadas"]:
                data_for_table.append(
                    {
                        "ID": m["id"],
                        "X": m["x"],
                        "Y": m["y"],
                    }
                )

            # Tabla interactiva
            st.dataframe(
                data_for_table, 
                hide_index=True,
                on_select="rerun",           # Re-renderiza al seleccionar algo
                selection_mode="single-row", # Solo una o ninguna
                key="mask_table_selection"   # Guarda el estado de la selección aquí
            )
            
            if st.button("Borrar todas", type="primary", key="btn_borrar_mascaras"):
                st.session_state["mascaras_generadas"] = []
                st.session_state["ultimo_click_mascara"] = None
                if "mask_table_selection" in st.session_state:
                    del st.session_state["mask_table_selection"]
                st.rerun()