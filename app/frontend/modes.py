"""Modos de interacción del frontend: define la lógica de medición y de generación
de máscaras, incluyendo manejo de clics y sincronización con el estado."""

from streamlit_image_coordinates import streamlit_image_coordinates
import streamlit.components.v1 as _components
from PIL import Image, ImageDraw
import math
import base64
import os
from io import BytesIO
import io
import csv
import json
from datetime import datetime
import numpy as np
import pandas as pd

from app.frontend.rendering import (
    build_viewer_image,
    draw_prompt_points,
    draw_mask_measurements,
    draw_scale,
)
from app.frontend.api_client import segmentar_con_prompts, segmentar_partes_automatico
from src.segmentacion.seg_partes.auto_partes import COLORS_LONG, COLORS_TRANS

# Colores RGBA para superponer múltiples máscaras con transparencia (modo máscara)
_OVERLAY_COLORS = [
        (255, 80,  80,  120),
        (80,  200, 80,  120),
        (80,  120, 255, 120),
        (255, 200, 0,   120),
        (200, 80,  200, 120),
        (0,   200, 200, 120),
    ]

# Ruta para componente de dibujo de cajas (modo máscara)
_BBOX_CANVAS_DIR = os.path.join(os.path.dirname(__file__), "bbox_canvas")
_bbox_canvas_component = _components.declare_component("bbox_canvas", path=_BBOX_CANVAS_DIR)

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
    with contenedor_info.container():
        st.info(
            """
            Selecciona **dos puntos** sobre la imagen para registrar una distancia real en milímetros.
            Cada medida queda guardada en la tabla con una etiqueta editable.
            """
        )
        with st.expander("Ver guía detallada", expanded=False):
            st.markdown(
                """
                1. Haz clic en el **primer punto anatómico**.
                2. Haz clic en el **segundo punto anatómico** para completar la medida.
                3. La distancia se calcula automáticamente en **mm** usando la escala calibrada.
                4. En la tabla puedes **renombrar** cada medida para dejar trazabilidad (ej.: ancho glabela, largo tórax).
                5. Usa el botón **Borrar todas** para reiniciar todas las mediciones del ejemplar actual.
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

def _render_bbox_canvas(st, img_pil: Image.Image, w: int, h: int, canvas_key: str):
    """
    Canvas interactivo (declare_component) para dibujar una caja arrastrando el ratón.
    Devuelve [x1, y1, x2, y2] en coordenadas del visor, o None si no hay caja.
    """
    buf = BytesIO()
    img_pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    result = _bbox_canvas_component(
        img_b64=b64,
        width=w,
        height=h,
        key=f"bbox_canvas_{canvas_key}",
        default=None,
    )

    if result and len(result) == 4:
        return [float(v) for v in result]
    return None

def _generar_mascara(st, image_file, positivos, negativos, box, actualizar_indice=None):
    """
    Llama al backend para generar una máscara y la guarda en el estado.
    Si actualizar_indice no es None, actualiza la entrada existente en vez de crear una nueva.
    """
    # Llamada a la API para segmentar con los prompts dados (puntos positivos, negativos y/o caja)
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
    # Si no hay índice para actualizar, creamos una nueva entrada en la lista de máscaras generadas
    else:
        # Crear nueva entrada para la máscara generada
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

        # Guardar la nueva máscara generada en el estado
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
    """Interfaz para el modo máscara."""

    if "mask_table_widget_key" not in st.session_state:
        st.session_state["mask_table_widget_key"] = 0

    # Recuperar selección activa (si existe) antes de dibujar la imagen
    if st.session_state.get("fuerza_mostrar_indice") is not None:
        st.session_state["mask_selected_indices"] = [st.session_state["fuerza_mostrar_indice"]]
        del st.session_state["fuerza_mostrar_indice"]

    n_mascaras = len(st.session_state.get("mascaras_generadas", []))
    selected_indices = [
        i for i in st.session_state.get("mask_selected_indices", [])
        if 0 <= i < n_mascaras
    ]
    st.session_state["mask_selected_indices"] = selected_indices

    # Índice único para operaciones que requieren una sola selección
    seleccion_indice = selected_indices[0] if len(selected_indices) == 1 else -1

    # --- Lógica para superposición de máscaras ---

    # Elegir qué imagen usar como base según la selección
    mascaras_generadas = st.session_state.get("mascaras_generadas", [])
    entrada_sel = mascaras_generadas[seleccion_indice] if seleccion_indice >= 0 else None

    img_orig_bytes = st.session_state.get("img_orig_bytes")
    def _get_orig_rgb():
        if img_orig_bytes:
            return Image.open(BytesIO(img_orig_bytes)).convert("RGB")
        return Image.open(image_file).convert("RGB")

    if len(selected_indices) == 0:
        base_img = _get_orig_rgb()
    elif len(selected_indices) == 1:
        e = mascaras_generadas[selected_indices[0]]
        base_img = e["img"].convert("RGB") if e.get("img") else _get_orig_rgb()
    else:
        # Superponer cada máscara seleccionada con un color distinto
        base_img = _get_orig_rgb().convert("RGBA")
        for ci, idx in enumerate(selected_indices):
            e = mascaras_generadas[idx]
            mask_bytes = e.get("mask_bytes")
            if not mask_bytes:
                continue
            mask_arr = np.array(Image.open(BytesIO(mask_bytes)).convert("L"))
            r, g, b, a_val = _OVERLAY_COLORS[ci % len(_OVERLAY_COLORS)]
            overlay = Image.new("RGBA", base_img.size, (r, g, b, 0))
            alpha_arr = (mask_arr > 127).astype(np.uint8) * a_val
            overlay.putalpha(Image.fromarray(alpha_arr, "L"))
            base_img = Image.alpha_composite(base_img, overlay)
        base_img = base_img.convert("RGB")
        
    # Overlay de segmentación automática de partes (solo colores, sin etiquetas)
    _auto_res = st.session_state.get("auto_partes_resultado")
    if _auto_res:
        _vista = st.session_state.get("auto_partes_vista", "Cefalón / Tórax / Pigidio")
        _res_ov = _auto_res["resultados_long" if "Cefalón" in _vista else "resultados_trans"]
        _col_ov = COLORS_LONG if "Cefalón" in _vista else COLORS_TRANS
        base_img = base_img.convert("RGBA")
        for _r, _c in zip(_res_ov, _col_ov):
            if not _r.get("mask_bytes"):
                continue
            _marr = np.array(Image.open(BytesIO(_r["mask_bytes"])).convert("L"))
            _ri, _gi, _bi = int(_c[1:3], 16), int(_c[3:5], 16), int(_c[5:7], 16)
            _layer = Image.new("RGBA", base_img.size, (_ri, _gi, _bi, 0))
            _layer.putalpha(Image.fromarray((_marr > 127).astype(np.uint8) * 110, "L"))
            base_img = Image.alpha_composite(base_img, _layer)
        base_img = base_img.convert("RGB")

    # Redimensionar la imagen al tamaño del visor manteniendo la relación de aspecto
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

        # Dibujar medidas guardadas (si las hay)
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

    tipo = st.session_state.get("mask_prompt_tipo", "Positivo")
    # Key de render del visor: cambia al variar selección o modo para evitar
    # que el componente reutilice un alto interno obsoleto y recorte la imagen.
    visor_key = (
        f"{st.session_state['mask_widget_key']}"
        f"_{st.session_state.get('mask_table_widget_key', 0)}"
        f"_{tipo}"
        f"_{tuple(sorted(selected_indices))}"
    )

    # Instrucciones para el usuario
    with contenedor_info.container():
        if tipo == "Caja":
            st.info(
                """
                **Caja (delimitación rápida):**
                Arrastra una caja sobre la región de interés y pulsa **Generar máscara**.
                Es el flujo más directo para segmentar una estructura concreta.
                """
            )
        else:
            st.info(
                """
                **Refinamiento por prompts:**
                Usa puntos **positivos** para incluir y **negativos** para excluir zonas.
                Después pulsa el botón **Generar máscara** para obtener segmentación y medidas automáticas.
                """
            )

        with st.expander("Ver guía detallada", expanded=False):
            st.markdown(
                """
                **Segmentación manual:**
                1. Elige el tipo de prompt: **Positivo** (incluir), **Negativo** (excluir) o **Caja** (delimitación rectangular).
                2. Añade prompts sobre la imagen según el tipo seleccionado.
                3. Pulsa **Generar máscara** para ejecutar la segmentación y obtener medidas.
                4. Revisa en la tabla cada resultado con su **ancho** y **alto** en mm.
                5. Usa **Deshacer último prompt** o **Limpiar prompts** para corregir.

                **Segmentación automática (🤖 Máscaras automáticas):**
                - Calcula automáticamente las partes anatómicas del trilobite a partir de su silueta.
                - Usa el eje principal de la máscara (PCA) para generar cajas y segmentar con SAM sin intervención manual.
                - Alterna entre dos clasificaciones con el selector que aparece tras el cálculo:
                    - **Cefalón / Tórax / Pigidio**: división longitudinal (cabeza → cola).
                    - **Pleurales / Lóbulo axial**: división transversal (izq. → der.).
                - Requiere haber segmentado previamente el trilobite completo.
                """
            )

    with contenedor_imagen:
        if tipo == "Caja":
            if st.session_state.get("mask_box_canvas"):
                bx = st.session_state["mask_box_canvas"]
                draw = ImageDraw.Draw(img_visor)
                draw.rectangle(
                    [bx[0] * ratio_escala, bx[1] * ratio_escala,
                     bx[2] * ratio_escala, bx[3] * ratio_escala],
                    outline="#FFA000", width=3,
                )

            # Canvas HTML interactivo: click-and-drag para dibujar el rectángulo
            coords = _render_bbox_canvas(
                st, img_visor, ancho_visor, alto_visor,
                canvas_key=visor_key
            )
            if coords:
                x1, y1, x2, y2 = coords
                st.session_state["mask_box_canvas"] = [
                    x1 / ratio_escala, y1 / ratio_escala,
                    x2 / ratio_escala, y2 / ratio_escala,
                ]
        else:
            # Visor de clicks para prompts positivos/negativos
            value = streamlit_image_coordinates(
                img_visor,
                key=f"mask_canvas_{visor_key}",
                use_column_width="always",
            )
            if value:
                rendered_w = int(value.get("width", img_visor.width) or img_visor.width)
                rendered_h = int(value.get("height", img_visor.height) or img_visor.height)
                scale_x = img_visor.width / rendered_w if rendered_w else 1.0
                scale_y = img_visor.height / rendered_h if rendered_h else 1.0
                point_visor = (value["x"] * scale_x, value["y"] * scale_y)

                if st.session_state["ultimo_click_mascara"] != point_visor:
                    st.session_state["ultimo_click_mascara"] = point_visor

                    # Convertir a reales para guardar en el estado (y luego enviar al backend)
                    point_real = (point_visor[0] / ratio_escala, point_visor[1] / ratio_escala)
                    if tipo == "Positivo":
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

                # Caja del canvas (modo arrastrar) tiene prioridad
                box = st.session_state.get("mask_box_canvas")

                # Fallback: caja guardada sin máscara en la entrada seleccionada
                idx_actualizar = None
                if box is None and entrada_sel and entrada_sel.get("box") and not entrada_sel.get("img"):
                    box = entrada_sel["box"]
                    idx_actualizar = seleccion_indice

                if not positivos and not negativos and box is None:
                    st.warning("Añade al menos un prompt (positivo, negativo o caja).")
                else:
                    with st.spinner("Generando máscara..."):
                        _generar_mascara(st, image_file, positivos, negativos, box, actualizar_indice=idx_actualizar)
                    st.session_state["mask_box_canvas"] = None
                    st.rerun()

        # Botón para deshacer el último prompt añadido
        with col_b:
            if st.button("Deshacer último prompt", use_container_width=True):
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
                st.session_state["mask_box_canvas"] = None
                st.session_state["mask_widget_key"] += 1
                st.rerun()

        # ── Segmentación automática de partes ────────────────────────────────
        col_auto_a, col_auto_b = st.columns([3, 1])
        with col_auto_a:
            if st.button("Generar máscaras automáticas", use_container_width=True, type="primary"):
                mask_trilo = st.session_state.get("mask_trilobite_bytes")
                if not mask_trilo:
                    st.warning("Primero segmenta el trilobite completo (paso anterior).")
                else:
                    with st.spinner("Calculando partes anatómicas…"):
                        _res = segmentar_partes_automatico(
                            image_file,
                            st.session_state["img_orig_bytes"],
                            mask_trilo,
                            px_mm=st.session_state.get("ratio"),
                        )
                    if _res.get("error"):
                        st.error(_res["error"])
                    else:
                        # Guardar para el overlay + radio toggle
                        st.session_state["auto_partes_resultado"] = _res
                        st.session_state["auto_partes_vista"] = "Cefalón / Tórax / Pigidio"
                        # Añadir las 6 partes a mascaras_generadas
                        for parte in _res["resultados_long"] + _res["resultados_trans"]:
                            if parte.get("img") is None:
                                continue
                            num = len(st.session_state["mascaras_generadas"]) + 1
                            st.session_state["mascaras_generadas"].append({
                                "id":         num,
                                "label":      parte["label"],
                                "n_pos":      0,
                                "n_neg":      0,
                                "img":        parte["img"],
                                "img_bytes":  parte["img_bytes"],
                                "box":        parte.get("box"),
                                "mask_bytes": parte.get("mask_bytes"),
                                "medidas":    parte.get("medidas"),
                            })
                        st.session_state["mask_widget_key"] += 1
                        st.rerun()

        with col_auto_b:
            if st.session_state.get("auto_partes_resultado"):
                if st.button("✕ Limpiar", use_container_width=True):
                    st.session_state["auto_partes_resultado"] = None
                    st.rerun()

        if st.session_state.get("auto_partes_resultado"):
            st.radio(
                "Máscaras a visualizar",
                ["Cefalón / Tórax / Pigidio", "Lóbulos axial y pleurales"],
                horizontal=True,
                key="auto_partes_vista",
            )

        # Mostrar tabla de máscaras/cajas generadas
        if st.session_state.get("mascaras_generadas"):
            col_sel_all, col_desel_all = st.columns(2)
            with col_sel_all:
                if st.button("☑ Seleccionar todas", use_container_width=True):
                    n = len(st.session_state["mascaras_generadas"])
                    st.session_state["mask_selected_indices"] = list(range(n))
                    st.rerun()
            with col_desel_all:
                if st.button("☐ Deseleccionar todas", use_container_width=True, disabled=len(selected_indices) == 0):
                    st.session_state["mask_selected_indices"] = []
                    st.rerun()

            # Construir datos para el editor con columna checkbox de selección
            # La key cambia con la selección para evitar que deltas antiguos del
            # data_editor sobreescriban el estado (p.ej. "Seleccionar todas")
            sel_set = set(selected_indices)
            rows_data = []
            for i, m in enumerate(st.session_state["mascaras_generadas"]):
                medidas = m.get("medidas") or {}
                rows_data.append({
                    "Selección": i in sel_set,
                    "Etiqueta": m["label"],
                    "Ancho (mm)": medidas.get("ancho_mm", "") or "",
                    "Alto (mm)": medidas.get("alto_mm", "") or "",
                })

            editor_key = (
                f"mask_data_editor"
                f"_{st.session_state['mask_table_widget_key']}"
                f"_{tuple(sorted(selected_indices))}"
            )

            # 1. Creamos el DataFrame
            df_para_editar = pd.DataFrame(rows_data)


            # 2. Renderizamos el editor
            edited_df = st.data_editor(
                df_para_editar,
                hide_index=True,
                key=editor_key,
                column_config={
                    "Selección": st.column_config.CheckboxColumn("Selección", default=False, width="small"),
                    "Etiqueta": st.column_config.TextColumn(
                        "Etiqueta (Validar)", # Nombre visual
                        help="Doble clic para corregir el nombre automático",
                        disabled=False # <--- PERMITIR EDICIÓN
                    ),
                    "Ancho (mm)": st.column_config.TextColumn("Ancho (mm)", disabled=True),
                    "Alto (mm)": st.column_config.TextColumn("Alto (mm)", disabled=True),
                },
                use_container_width=True,
            )

            # 3. SINCRONIZACIÓN DE DATOS (Checkboxes y Etiquetas)
            
            # Sincronizar nombres corregidos por el usuario
            for i, row in edited_df.iterrows():
                # Comparamos el nombre actual en el estado con el de la fila del editor
                if st.session_state["mascaras_generadas"][i]["label"] != row["Etiqueta"]:
                    st.session_state["mascaras_generadas"][i]["label"] = row["Etiqueta"]
                    # Opcional: st.toast(f"Etiqueta {i+1} actualizada") 

            # Sincronizar checkboxes de selección
            new_selected = [i for i, v in enumerate(edited_df["Selección"]) if v]
            if sorted(new_selected) != sorted(selected_indices):
                st.session_state["mask_selected_indices"] = new_selected
                st.rerun()

            col_d, col_export, col_e, col_f = st.columns(4)

            n_sel = len(selected_indices)

            # Exportación de resultados desde un único botón desplegable
            with col_export:
                nombre_base = os.path.splitext(image_file.name)[0]
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                mascaras = st.session_state.get("mascaras_generadas", [])
                mediciones = st.session_state.get("mediciones", [])

                with st.popover("Exportar", use_container_width=True):
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    writer.writerow(["tipo", "etiqueta", "ancho_mm", "alto_mm", "dist_mm"])
                    for m in mascaras:
                        med = m.get("medidas") or {}
                        writer.writerow([
                            "mascara",
                            m.get("label", ""),
                            med.get("ancho_mm", ""),
                            med.get("alto_mm", ""),
                            "",
                        ])
                    for med in mediciones:
                        writer.writerow([
                            "medicion_manual",
                            med.get("label", ""),
                            "",
                            "",
                            med.get("dist_mm", ""),
                        ])

                    export = {
                        "imagen": image_file.name,
                        "ratio_px_mm": st.session_state.get("ratio"),
                        "mascaras": [
                            {
                                "id": m.get("id"),
                                "etiqueta": m.get("label"),
                                "ancho_mm": (m.get("medidas") or {}).get("ancho_mm"),
                                "alto_mm": (m.get("medidas") or {}).get("alto_mm"),
                                "n_prompts_positivos": m.get("n_pos", 0),
                                "n_prompts_negativos": m.get("n_neg", 0),
                            }
                            for m in mascaras
                        ],
                        "mediciones_manuales": [
                            {
                                "etiqueta": med.get("label"),
                                "dist_mm": med.get("dist_mm"),
                                "p1": list(med.get("p1", [])),
                                "p2": list(med.get("p2", [])),
                            }
                            for med in mediciones
                        ],
                    }

                    st.download_button(
                        label="Descargar CSV",
                        data=buf.getvalue().encode("utf-8"),
                        file_name=f"{nombre_base}_{timestamp}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                    st.download_button(
                        label="Descargar JSON",
                        data=json.dumps(export, ensure_ascii=False, indent=2).encode("utf-8"),
                        file_name=f"{nombre_base}_{timestamp}.json",
                        mime="application/json",
                        use_container_width=True,
                    )

            # Editar etiqueta solo cuando hay exactamente una máscara seleccionada
            if n_sel == 1:
                selected_mask = st.session_state["mascaras_generadas"][selected_indices[0]]
                with col_d:
                    nueva_etiqueta = st.text_input(
                        label="Editar etiqueta",
                        label_visibility="collapsed",
                        placeholder="Editar etiqueta",
                        value=selected_mask["label"],
                        key=f"mask_label_input_{selected_mask.get('id')}",
                    )
                    if nueva_etiqueta.strip() and nueva_etiqueta != selected_mask["label"]:
                        selected_mask["label"] = nueva_etiqueta.strip()
                        st.rerun()

            # Botón para borrar las seleccionadas
            with col_e:
                label_borrar = f"Borrar seleccionadas ({n_sel})" if n_sel > 1 else "Borrar seleccionada"
                if st.button(
                    label_borrar,
                    key="btn_borrar_mascara_seleccionada",
                    use_container_width=True,
                    disabled=n_sel == 0,
                ):
                    # Borrar en orden inverso para no desplazar índices
                    for idx in sorted(selected_indices, reverse=True):
                        st.session_state["mascaras_generadas"].pop(idx)
                    st.session_state["mask_selected_indices"] = []
                    st.session_state["mask_table_widget_key"] += 1
                    st.rerun()

            # Botón para borrar todas
            with col_f:
                if st.button("Borrar todas", type="primary", key="btn_borrar_mascaras", use_container_width=True):
                    st.session_state["mascaras_generadas"] = []
                    st.session_state["mask_prompts_positivos"] = []
                    st.session_state["mask_prompts_negativos"] = []
                    st.session_state["mask_box_clicks"] = []
                    st.session_state["ultimo_click_mascara"] = None
                    st.session_state["mask_selected_indices"] = []
                    st.session_state["mask_table_widget_key"] += 1
                    st.rerun()