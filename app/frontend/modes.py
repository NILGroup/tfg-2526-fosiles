"""Modos de interacción del frontend: define la lógica de medición y de generación
de máscaras, incluyendo manejo de clics y sincronización con el estado."""

from streamlit_image_coordinates import streamlit_image_coordinates
from PIL import Image
import math
from io import BytesIO

from app.frontend.rendering import build_viewer_image, draw_prompt_points
from app.frontend.api_client import segmentar_con_prompts

def render_medicion_mode(st, contenedor_imagen, contenedor_info, contenedor_lista_medidas, ancho_visor: int) -> None:
    """Interfaz para el modo de medición."""

    original = st.session_state["img_medicion"]
    img_final_visor, ratio_escala, _ = build_viewer_image(
        original,
        st.session_state["mediciones"],
        st.session_state["clicks_temp"],
        ancho_visor,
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
        # Obtener coordenadas del clic
        value = streamlit_image_coordinates(
            img_final_visor,
            key=f"canvas_{st.session_state['widget_key']}",
            use_column_width="always", # la imagen se adapta al ancho del contenedor
        )

    # Capturar lógica de clic
    if value:
        # Normalizar las coordenadas al sistema del visor interno
        rendered_w = int(value.get("width", img_final_visor.width) or img_final_visor.width)
        rendered_h = int(value.get("height", img_final_visor.height) or img_final_visor.height)

        scale_x = img_final_visor.width / rendered_w if rendered_w else 1.0
        scale_y = img_final_visor.height / rendered_h if rendered_h else 1.0
        point = (value["x"] * scale_x, value["y"] * scale_y)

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

def render_mask_mode(st, image_file, contenedor_imagen, contenedor_info, contenedor_lista_medidas, ancho_visor: int) -> None:
    """Interfaz para el modo de máscara generada por un clic."""

    # Recuperar la selección de la tabla antes de dibujar la imagen
    seleccion_indice = -1
    
    # Si se acaba de generar una máscara, se muestra
    if st.session_state.get("fuerza_mostrar_indice") is not None:
        seleccion_indice = st.session_state["fuerza_mostrar_indice"]
        # Limpiar el flag para que las siguientes interacciones usen la selección normal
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
        img_orig_bytes = st.session_state.get("img_orig_bytes")
        if img_orig_bytes:
            base_img = Image.open(BytesIO(img_orig_bytes)).convert("RGB")
        else:
            base_img = Image.open(image_file).convert("RGB")
        
    w_original, h_original = base_img.size
    ratio_escala = ancho_visor / w_original
    alto_visor = int(h_original * ratio_escala)

    img_visor = base_img.resize((ancho_visor, alto_visor)).convert("RGB")

    # Dibuja prompts acumulados en el visor para facilitar edición interactiva
    draw_prompt_points(st, img_visor, ratio_escala)

    # Instrucciones para el usuario
    contenedor_info.info(
        """
        **Modo Máscaras:**
        1. Selecciona el tipo de prompt (**Positivo** o **Negativo**).
        2. Haz clic para **acumular** prompts en la imagen.
        3. Pulsa **Generar máscara** para predecir a partir de los prompts.
        4. Selecciona una fila de la tabla para visualizar máscaras ya generadas.
        """
    )

    with contenedor_imagen:
        # Obtener coordenadas del clic
        value = streamlit_image_coordinates(
            img_visor,
            key=f"mask_canvas_{st.session_state['mask_widget_key']}",
            use_column_width="always",
        )

    # Capturar lógica de clic
    if value:
        # Normalizar las coordenadas al sistema del visor interno
        rendered_w = int(value.get("width", img_visor.width) or img_visor.width)
        rendered_h = int(value.get("height", img_visor.height) or img_visor.height)

        scale_x = img_visor.width / rendered_w if rendered_w else 1.0
        scale_y = img_visor.height / rendered_h if rendered_h else 1.0
        point_visor = (value["x"] * scale_x, value["y"] * scale_y)

        # Actualiar el último click
        if st.session_state["ultimo_click_mascara"] != point_visor:
            st.session_state["ultimo_click_mascara"] = point_visor
            
            # Convertir a reales
            point_real = (point_visor[0] / ratio_escala, point_visor[1] / ratio_escala)
            if st.session_state.get("mask_prompt_tipo", "Positivo") == "Positivo":
                st.session_state["mask_prompts_positivos"].append(point_real)
            else:
                st.session_state["mask_prompts_negativos"].append(point_real)
            st.session_state["mask_widget_key"] += 1
            st.rerun()

    # Tabla con las máscaras generadas
    with contenedor_lista_medidas:
        st.radio(
            "Tipo de prompt para el siguiente clic",
            ["Positivo", "Negativo"],
            horizontal=True,
            key="mask_prompt_tipo",
        )

        # 3 columnas para los botones de acción
        col_a, col_b, col_c = st.columns(3)

        # Botón para generar máscara con los prompts acumulados
        with col_a:
            if st.button("Generar máscara", type="primary", use_container_width=True):
                positivos = st.session_state.get("mask_prompts_positivos", [])
                negativos = st.session_state.get("mask_prompts_negativos", [])
                if not positivos and not negativos:
                    st.warning("Añade al menos un prompt positivo o negativo.")
                else:
                    with st.spinner("Generando máscara..."):
                        # Llamada al backend para generar la máscara
                        result = segmentar_con_prompts(
                            image_file=image_file,
                            img_bytes=st.session_state["img_orig_bytes"],
                            prompts_positivos=positivos,
                            prompts_negativos=negativos,
                            mask_base_bytes=st.session_state.get("mask_trilobite_bytes"),
                        )
                    if result.get("error"):
                        st.error(result["error"])
                    else:
                        # Generar etiqueta automática
                        num_medida = len(st.session_state["mascaras_generadas"]) + 1
                        etiqueta = f"Máscara {num_medida}"

                        # Se guarda la máscara generada en el estado
                        st.session_state["mascaras_generadas"].append(
                            {
                                "id": num_medida,
                                "label": etiqueta,
                                "n_pos": len(positivos),
                                "n_neg": len(negativos),
                                "img": result["img"],
                                "img_bytes": result["img_bytes"],
                            }
                        )

                        # Limpiar prompts
                        st.session_state["mask_prompts_positivos"] = []
                        st.session_state["mask_prompts_negativos"] = []
                        st.session_state["ultimo_click_mascara"] = None
                        st.session_state["mask_widget_key"] += 1
                        st.session_state["fuerza_mostrar_indice"] = len(st.session_state["mascaras_generadas"]) - 1
                        st.rerun()

        # Botón para deshacer el último prompt añadido
        with col_b:
            if st.button("Deshacer último", use_container_width=True):
                tipo = st.session_state.get("mask_prompt_tipo", "Positivo")
                if tipo == "Positivo" and st.session_state.get("mask_prompts_positivos"):
                    st.session_state["mask_prompts_positivos"].pop()
                    st.session_state["mask_widget_key"] += 1
                    st.rerun()
                if tipo == "Negativo" and st.session_state.get("mask_prompts_negativos"):
                    st.session_state["mask_prompts_negativos"].pop()
                    st.session_state["mask_widget_key"] += 1
                    st.rerun()

        # Botón para limpiar todos los prompts acumulados
        with col_c:
            if st.button("Limpiar prompts", use_container_width=True):
                st.session_state["mask_prompts_positivos"] = []
                st.session_state["mask_prompts_negativos"] = []
                st.session_state["mask_widget_key"] += 1
                st.rerun()

        # Mostrar tabla de máscaras generadas
        if st.session_state.get("mascaras_generadas"):
            data_for_table = []
            for m in st.session_state["mascaras_generadas"]:
                data_for_table.append(
                    {
                        "ID": m["id"],
                        "Etiqueta": m["label"],
                        "Prompts +": m.get("n_pos", 1),
                        "Prompts -": m.get("n_neg", 0),
                    }
                )

            # Tabla de selección (decide qué máscara se muestra en el visor)
            st.dataframe(
                data_for_table,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="mask_table_selection",
                column_config={
                    "ID": None,
                },
            )

            col_d, col_e, col_f = st.columns(3)

            # Edición de etiqueta para la máscara seleccionada
            selected_idx = -1
            selection_state = st.session_state.get("mask_table_selection")
            if isinstance(selection_state, dict) and "selection" in selection_state:
                rows = selection_state["selection"].get("rows", [])
                if rows:
                    selected_idx = rows[0]

            if 0 <= selected_idx < len(st.session_state["mascaras_generadas"]):
                selected_mask = st.session_state["mascaras_generadas"][selected_idx]
                # Campo de texto para editar la etiqueta de la máscara seleccionada
                with col_d:
                    nueva_etiqueta = st.text_input(
                        label="Editar etiqueta",
                        label_visibility="collapsed",
                        placeholder="Editar etiqueta",
                        value = selected_mask["label"],
                        key=f"mask_label_input_{selected_mask.get('id')}",
                    )
                    # Si la etiqueta ha cambiado, actualizarla
                    if nueva_etiqueta != selected_mask["label"]:
                        selected_mask["label"] = nueva_etiqueta.strip()
                        st.rerun()

            # Botón para borrar todas las máscaras generadas
            with col_f:
                if st.button("Borrar todas", type="primary", key="btn_borrar_mascaras", use_container_width=True):
                    st.session_state["mascaras_generadas"] = []
                    st.session_state["mask_prompts_positivos"] = []
                    st.session_state["mask_prompts_negativos"] = []
                    st.session_state["ultimo_click_mascara"] = None
                    if "mask_table_selection" in st.session_state:
                        del st.session_state["mask_table_selection"]
                    st.rerun()