"""Modos de interacción del frontend: define la lógica de medición y de generación
de máscaras, incluyendo manejo de clics y sincronización con el estado."""

from streamlit_image_coordinates import streamlit_image_coordinates
from PIL import Image, ImageDraw
import math
from io import BytesIO

from app.frontend.rendering import (
    build_viewer_image,
    draw_prompt_points,
    draw_mask_measurements,
    draw_scale,
)
from app.frontend.api_client import segmentar_con_prompts

def render_medicion_mode(st, contenedor_imagen, contenedor_info, contenedor_lista_medidas, ancho_visor: int) -> None:
    """Interfaz para el modo de medición."""

    original = st.session_state["img_medicion"]
    if original is None:
        st.warning("No hay imagen de medición disponible. Segmenta primero el trilobite.")
        return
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

def _generar_mascara(st, image_file, positivos, negativos, box, actualizar_indice=None):
    """Llama al backend para generar una máscara y la guarda en el estado.

    Si actualizar_indice no es None, actualiza la entrada existente en vez de crear una nueva.
    """
    result = segmentar_con_prompts(
        image_file=image_file,
        img_bytes=st.session_state["img_orig_bytes"],
        prompts_positivos=positivos,
        prompts_negativos=negativos,
        mask_base_bytes=st.session_state.get("mask_trilobite_bytes"),
        box=box,
        px_mm=st.session_state.get("ratio"),
    )
    if result.get("error"):
        st.error(result["error"])
        return

    if actualizar_indice is not None:
        # Actualizar entrada existente (caja sin máscara) con los resultados de SAM
        entrada = st.session_state["mascaras_generadas"][actualizar_indice]
        entrada["img"] = result["img"]
        entrada["img_bytes"] = result["img_bytes"]
        entrada["n_pos"] = len(positivos)
        entrada["n_neg"] = len(negativos)
        if result.get("mask_bytes"):
            entrada["mask_bytes"] = result["mask_bytes"]
        if result.get("medidas"):
            entrada["medidas"] = result["medidas"]
        idx = actualizar_indice
    else:
        num_medida = len(st.session_state["mascaras_generadas"]) + 1
        etiqueta = f"Máscara {num_medida}"

        entrada = {
            "id": num_medida,
            "label": etiqueta,
            "n_pos": len(positivos),
            "n_neg": len(negativos),
            "img": result["img"],
            "img_bytes": result["img_bytes"],
        }
        if result.get("mask_bytes"):
            entrada["mask_bytes"] = result["mask_bytes"]
        if result.get("medidas"):
            entrada["medidas"] = result["medidas"]
        if box:
            entrada["box"] = box

        st.session_state["mascaras_generadas"].append(entrada)
        idx = len(st.session_state["mascaras_generadas"]) - 1

    # Limpiar prompts
    st.session_state["mask_prompts_positivos"] = []
    st.session_state["mask_prompts_negativos"] = []
    st.session_state["mask_box_clicks"] = []
    st.session_state["ultimo_click_mascara"] = None
    st.session_state["mask_widget_key"] += 1
    st.session_state["fuerza_mostrar_indice"] = idx


def render_mask_mode(st, image_file, contenedor_imagen, contenedor_info, contenedor_lista_medidas, ancho_visor: int) -> None:
    """Interfaz para el modo de máscara generada por un clic."""

    # Recuperar la selección de la tabla antes de dibujar la imagen
    seleccion_indice = -1

    # Si se acaba de generar una máscara, se muestra
    if st.session_state.get("fuerza_mostrar_indice") is not None:
        seleccion_indice = st.session_state["fuerza_mostrar_indice"]
        del st.session_state["fuerza_mostrar_indice"]

    # Por defecto, mostrar la última máscara generada
    elif st.session_state.get("mascaras_generadas"):
        seleccion_indice = len(st.session_state["mascaras_generadas"]) - 1

    # Elegir qué imagen usar como base según la selección
    entrada_sel = None
    if seleccion_indice >= 0 and st.session_state.get("mascaras_generadas"):
        entrada_sel = st.session_state["mascaras_generadas"][seleccion_indice]

    if entrada_sel and entrada_sel.get("img"):
        # Coger la imagen de la máscara seleccionada en la tabla
        base_img = entrada_sel["img"].convert("RGB")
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

    # Dibujar escala de 1mm
    draw_scale(
        img_visor,
        st.session_state.get("ratio"),
        st.session_state.get("escala_ref"),
        ratio_escala,
    )

    # Dibuja medidas o caja de la entrada seleccionada
    if entrada_sel:
        medidas = entrada_sel.get("medidas")
        if medidas:
            draw_mask_measurements(img_visor, medidas, ratio_escala)
        # Dibujar caja guardada (sin máscara aún)
        if entrada_sel.get("box") and not entrada_sel.get("img"):
            bx = entrada_sel["box"]
            draw = ImageDraw.Draw(img_visor)
            draw.rectangle(
                [bx[0] * ratio_escala, bx[1] * ratio_escala,
                 bx[2] * ratio_escala, bx[3] * ratio_escala],
                outline="#FFA000", width=3,
            )

    # Dibuja prompts acumulados en el visor para facilitar edición interactiva
    draw_prompt_points(st, img_visor, ratio_escala)

    # Instrucciones para el usuario
    contenedor_info.info(
        """
        **Modo Máscaras:**
        1. Selecciona el tipo de prompt: **Positivo**, **Negativo** o **Caja**.
        2. Haz clic para **acumular** prompts. En modo Caja, haz **dos clics** para definir las esquinas.
        3. Pulsa **Generar máscara** para predecir a partir de los prompts.
        4. Las máscaras se miden automáticamente (ancho y alto reales).
        5. Selecciona una fila de la tabla para visualizar máscaras ya generadas.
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
            tipo = st.session_state.get("mask_prompt_tipo", "Positivo")

            if tipo == "Caja":
                # Si ya hay 2 clicks, guardar la caja en la tabla y reiniciar
                if len(st.session_state["mask_box_clicks"]) >= 2:
                    st.session_state["mask_box_clicks"] = []
                st.session_state["mask_box_clicks"].append(point_real)

                # Con 2 clicks, guardar caja en la tabla con medidas
                if len(st.session_state["mask_box_clicks"]) == 2:
                    bc = st.session_state["mask_box_clicks"]
                    x1, y1 = bc[0]
                    x2, y2 = bc[1]
                    box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
                    num = len(st.session_state["mascaras_generadas"]) + 1

                    # Calcular medidas de la caja directamente con px/mm
                    medidas_caja = None
                    ratio_px_mm = st.session_state.get("ratio")
                    if ratio_px_mm and ratio_px_mm > 0:
                        ancho_px = box[2] - box[0]
                        alto_px = box[3] - box[1]
                        medidas_caja = {
                            "ancho_mm": round(ancho_px / ratio_px_mm, 2),
                            "alto_mm": round(alto_px / ratio_px_mm, 2),
                            "linea_ancho": {
                                "p1": (box[0], (box[1] + box[3]) / 2),
                                "p2": (box[2], (box[1] + box[3]) / 2),
                            },
                            "linea_alto": {
                                "p1": ((box[0] + box[2]) / 2, box[1]),
                                "p2": ((box[0] + box[2]) / 2, box[3]),
                            },
                        }

                    st.session_state["mascaras_generadas"].append({
                        "id": num,
                        "label": f"Caja {num}",
                        "n_pos": 0,
                        "n_neg": 0,
                        "box": box,
                        "medidas": medidas_caja,
                        "img": None,
                        "img_bytes": None,
                    })
                    st.session_state["mask_box_clicks"] = []
                    st.session_state["fuerza_mostrar_indice"] = len(st.session_state["mascaras_generadas"]) - 1
            elif tipo == "Positivo":
                st.session_state["mask_prompts_positivos"].append(point_real)
            else:
                st.session_state["mask_prompts_negativos"].append(point_real)
            st.session_state["mask_widget_key"] += 1
            st.rerun()

    # Tabla con las máscaras generadas
    with contenedor_lista_medidas:
        st.radio(
            "Tipo de prompt para el siguiente clic",
            ["Positivo", "Negativo", "Caja"],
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
                box_clicks = st.session_state.get("mask_box_clicks", [])

                box = None
                if len(box_clicks) >= 2:
                    x1, y1 = box_clicks[0]
                    x2, y2 = box_clicks[1]
                    box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

                # Si no hay box de clicks pendientes, buscar caja sin máscara en la entrada seleccionada
                idx_actualizar = None
                if box is None and entrada_sel and entrada_sel.get("box") and not entrada_sel.get("img"):
                    box = entrada_sel["box"]
                    idx_actualizar = seleccion_indice

                if not positivos and not negativos and box is None:
                    st.warning("Añade al menos un prompt (positivo, negativo o caja).")
                else:
                    with st.spinner("Generando máscara..."):
                        _generar_mascara(st, image_file, positivos, negativos, box, actualizar_indice=idx_actualizar)
                    st.rerun()

        # Botón para deshacer el último prompt añadido
        with col_b:
            if st.button("Deshacer último", use_container_width=True):
                tipo = st.session_state.get("mask_prompt_tipo", "Positivo")
                changed = False
                if tipo == "Caja" and st.session_state.get("mask_box_clicks"):
                    st.session_state["mask_box_clicks"].pop()
                    changed = True
                elif tipo == "Positivo" and st.session_state.get("mask_prompts_positivos"):
                    st.session_state["mask_prompts_positivos"].pop()
                    changed = True
                elif tipo == "Negativo" and st.session_state.get("mask_prompts_negativos"):
                    st.session_state["mask_prompts_negativos"].pop()
                    changed = True
                if changed:
                    st.session_state["mask_widget_key"] += 1
                    st.rerun()

        # Botón para limpiar todos los prompts acumulados
        with col_c:
            if st.button("Limpiar prompts", use_container_width=True):
                st.session_state["mask_prompts_positivos"] = []
                st.session_state["mask_prompts_negativos"] = []
                st.session_state["mask_box_clicks"] = []
                st.session_state["mask_widget_key"] += 1
                st.rerun()

        # Mostrar tabla de máscaras/cajas generadas
        if st.session_state.get("mascaras_generadas"):
            data_for_table = []
            for m in st.session_state["mascaras_generadas"]:
                tiene_mascara = m.get("img") is not None
                row = {
                    "ID": m["id"],
                    "Etiqueta": m["label"],
                    "Tipo": "Máscara" if tiene_mascara else "Caja",
                }
                medidas = m.get("medidas")
                if medidas:
                    row["Ancho (mm)"] = medidas.get("ancho_mm", "")
                    row["Alto (mm)"] = medidas.get("alto_mm", "")
                else:
                    row["Ancho (mm)"] = ""
                    row["Alto (mm)"] = ""
                data_for_table.append(row)

            edited_df = st.data_editor(
                data_for_table,
                hide_index=True,
                num_rows="dynamic",
                key="mask_table_editor",
                column_config={
                    "ID": None,
                    "Etiqueta": st.column_config.TextColumn(
                        "Etiqueta",
                        help="Haz doble clic para editar el nombre",
                        required=True,
                    ),
                    "Tipo": st.column_config.TextColumn("Tipo", disabled=True),
                    "Ancho (mm)": st.column_config.NumberColumn("Ancho (mm)", format="%.2f", disabled=True),
                    "Alto (mm)": st.column_config.NumberColumn("Alto (mm)", format="%.2f", disabled=True),
                },
                disabled=["Tipo", "Ancho (mm)", "Alto (mm)"],
            )

            # Sincronizar borrados
            if len(edited_df) < len(st.session_state["mascaras_generadas"]):
                ids_restantes = [row["ID"] for row in edited_df]
                id_to_mask = {m["id"]: m for m in st.session_state["mascaras_generadas"]}
                st.session_state["mascaras_generadas"] = [id_to_mask[i] for i in ids_restantes if i in id_to_mask]
                st.rerun()

            # Sincronizar cambios de etiqueta
            elif len(edited_df) == len(st.session_state["mascaras_generadas"]):
                cambios = False
                for row in edited_df:
                    for m in st.session_state["mascaras_generadas"]:
                        if m["id"] == row["ID"] and m["label"] != row["Etiqueta"]:
                            m["label"] = row["Etiqueta"]
                            cambios = True
                if cambios:
                    st.rerun()

            # Botón para borrar todas
            if st.button("Borrar todas", type="primary", key="btn_borrar_mascaras"):
                st.session_state["mascaras_generadas"] = []
                st.session_state["mask_prompts_positivos"] = []
                st.session_state["mask_prompts_negativos"] = []
                st.session_state["mask_box_clicks"] = []
                st.session_state["ultimo_click_mascara"] = None
                st.rerun()