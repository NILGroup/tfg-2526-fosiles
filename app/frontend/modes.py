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
    draw_scalebar,
)
from app.frontend.api_client import (
    segmentar_con_prompts,
    segmentar_partes_automatico,
    obtener_contorno,
)

# Colores RGBA para superponer múltiples máscaras con transparencia (modo máscara)
_OVERLAY_COLORS = [
        (28, 201, 188,  120), # azul claro
        (25, 105, 191,  120), # azul medio
        (217, 71, 63, 120), # anaranjado
        (76, 189, 60, 120), # verde
        (199, 58, 162, 120), # morado
    ]

# Versión de build para forzar recarga del iframe del componente cuando cambia JS.
_CANVAS_BUILD = "20260426_06"

# Ruta para componente de dibujo de cajas (modo máscara)
_BBOX_CANVAS_DIR = os.path.join(os.path.dirname(__file__), "bbox_canvas")
_bbox_canvas_component = _components.declare_component(
    f"bbox_canvas_{_CANVAS_BUILD}",
    path=_BBOX_CANVAS_DIR,
)

# Ruta para componente de edición interactiva de líneas y cajas
_EDIT_CANVAS_DIR = os.path.join(os.path.dirname(__file__), "edit_canvas")
_edit_canvas_component = _components.declare_component(
    f"edit_canvas_{_CANVAS_BUILD}",
    path=_EDIT_CANVAS_DIR,
)


# --------------------------------------------------
# -------------- FUNCIONES PRIVADAS ----------------
# --------------------------------------------------
def _render_bbox_canvas(st, img_pil: Image.Image, w: int, h: int, canvas_key: str,
                        current_box: list = None):
    """
    Canvas interactivo para dibujar o editar una caja arrastrando el ratón.
    current_box: [x1, y1, x2, y2] en coordenadas del visor (para mostrar handles editables).
    Devuelve [x1, y1, x2, y2] en coordenadas del visor, o None si no hay cambio.
    """
    buf = BytesIO()
    img_pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    result = _bbox_canvas_component(
        img_b64=b64,
        width=w,
        height=h,
        current_box=current_box,
        key=f"bbox_canvas_{canvas_key}_{_CANVAS_BUILD}",
        default=None,
    )

    if result and len(result) == 4:
        return [float(v) for v in result]
    return None


def _render_edit_canvas(
    img_pil: Image.Image,
    w: int,
    h: int,
    canvas_key: str,
    measurements: list = None,
    mask_lines: list = None,
    boxes: list = None,
    ratio_escala: float = 1.0,
    px_mm: float = 1.0,
):
    """
    Canvas interactivo para editar extremos de líneas de medición y cajas.
    Devuelve un dict con el cambio realizado, o None si no hubo interacción.
    """
    buf = BytesIO()
    img_pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return _edit_canvas_component(
        img_b64=b64,
        width=w,
        height=h,
        measurements=measurements or [],
        mask_lines=mask_lines or [],
        boxes=boxes or [],
        ratio_escala=ratio_escala,
        px_mm=px_mm,
        key=f"edit_canvas_{canvas_key}_{_CANVAS_BUILD}",
        default=None,
    )


def _actualizar_medicion(st, result: dict, ratio_escala: float) -> None:
    """Recalcula posición y distancia de una medición manual tras arrastrar un extremo."""
    idx = result["id"]
    mediciones = st.session_state["mediciones"]
    if idx >= len(mediciones):
        return
    p1_v = result["p1"]
    p2_v = result["p2"]
    p1_real = (p1_v[0] / ratio_escala, p1_v[1] / ratio_escala)
    p2_real = (p2_v[0] / ratio_escala, p2_v[1] / ratio_escala)
    dist_px_real = math.dist(p1_real, p2_real)
    dist_mm = dist_px_real / st.session_state["ratio"]
    mediciones[idx]["p1"] = p1_real
    mediciones[idx]["p2"] = p2_real
    mediciones[idx]["dist_mm"] = dist_mm


def _actualizar_linea_mascara(st, result: dict, ratio_escala: float) -> None:
    """Recalcula ancho o alto de una máscara tras arrastrar un extremo de su línea."""
    mask_id   = result["mask_id"]
    line_type = result["line_type"]
    mascaras  = st.session_state["mascaras_generadas"]
    if mask_id >= len(mascaras):
        return
    medidas = mascaras[mask_id].get("medidas")
    if medidas is None:
        return
    p1_v = result["p1"]
    p2_v = result["p2"]
    p1_real = (p1_v[0] / ratio_escala, p1_v[1] / ratio_escala)
    p2_real = (p2_v[0] / ratio_escala, p2_v[1] / ratio_escala)
    px_mm = st.session_state.get("ratio") or 1.0
    dist_mm = math.dist(p1_real, p2_real) / px_mm
    key_linea = "linea_ancho" if line_type == "ancho" else "linea_alto"
    key_valor = "ancho_mm"    if line_type == "ancho" else "alto_mm"
    medidas[key_linea] = {"p1": p1_real, "p2": p2_real}
    medidas[key_valor] = round(dist_mm, 4)


def _generar_mascara(st, image_file, positivos, negativos, box, actualizar_indice=None, mask_ref_bytes=None):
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
        mask_ref_bytes=mask_ref_bytes,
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
        etiqueta_inferida = result.get("etiqueta_inferida")
        etiqueta = etiqueta_inferida or f"Máscara {num_medida}"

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
    st.session_state["mask_prompt_canvas_key"] = st.session_state.get("mask_prompt_canvas_key", 0) + 1
    st.session_state["mask_widget_key"] += 1
    # Mostrar inmediatamente la máscara recién generada/actualizada.
    st.session_state["mask_selected_indices"] = [idx]


def _clear_mask_prompts_state(st):
    """Limpia los prompts del visor de la sesión."""
    st.session_state["mask_prompts_positivos"] = []
    st.session_state["mask_prompts_negativos"] = []
    st.session_state["mask_box_clicks"] = []
    st.session_state["mask_box_canvas"] = None
    st.session_state["ultimo_click_mascara"] = None
    st.session_state["mask_prompt_canvas_key"] = st.session_state.get("mask_prompt_canvas_key", 0) + 1
    if "mask_widget_key" in st.session_state:
        st.session_state["mask_widget_key"] += 1
    else:
        st.session_state["mask_widget_key"] = 1


# ---------------------------------------------
# -------------- MODO MEDICIÓN ----------------
# ---------------------------------------------
def render_medicion_mode(st, contenedor_imagen, contenedor_info, contenedor_lista_medidas, ancho_visor: int) -> None:
    """Interfaz para el modo de medición."""

    original = st.session_state["img_medicion"]
    if original is None:
        st.warning("No hay imagen de medición disponible. Segmenta primero el trilobite.")
        return

    edit_mode = st.session_state.get("edit_mode_medicion", False)

    img_final_visor, ratio_escala, alto_visor = build_viewer_image(
        original,
        [] if edit_mode else st.session_state["mediciones"],
        [] if edit_mode else st.session_state["clicks_temp"],
        ancho_visor,
        st.session_state["ratio"],
        st.session_state["escala_ref"],
    )

    # Instrucciones para el usuario
    with contenedor_info.container():
        if edit_mode:
            st.info(
                "**Modo edición:** arrastra los extremos de cada medida para ajustar su posición. "
                "La distancia se recalcula automáticamente."
            )
        else:
            st.info(
                """
                Selecciona **dos puntos** sobre la imagen para registrar una distancia real en milímetros.
                Cada medida queda registrada en la tabla con una etiqueta editable.
                """
            )
        with st.expander("Ver guía detallada", expanded=False):
            st.markdown(
                """
                1. Haz clic en el **primer punto anatómico**.
                2. Haz clic en el **segundo punto anatómico** para completar la medida.
                3. La distancia se calcula automáticamente en **milímetros (mm)** usando la escala calibrada.
                4. En la tabla puedes **renombrar** cada medida para dejar trazabilidad (ej.: ancho glabela, largo tórax).
                5. Activa el botón **Editar medidas** para modificar las medidas arrastrando sus extremos.
                6. Usa el botón **Borrar seleccionadas/todas** para eliminar mediciones del ejemplar actual.
                """
            )

    with contenedor_imagen:
        if edit_mode:
            measurements_visor = [
                {
                    "id": i,
                    "p1": [m["p1"][0] * ratio_escala, m["p1"][1] * ratio_escala],
                    "p2": [m["p2"][0] * ratio_escala, m["p2"][1] * ratio_escala],
                    "label": m["label"],
                }
                for i, m in enumerate(st.session_state["mediciones"])
            ]
            edit_result = _render_edit_canvas(
                img_final_visor, ancho_visor, alto_visor,
                canvas_key="med_edit",
                measurements=measurements_visor,
                ratio_escala=ratio_escala,
                px_mm=st.session_state.get("ratio", 1.0) or 1.0,
            )
            _ultimo_med = st.session_state.get("_ultimo_edit_med")
            if edit_result and edit_result != _ultimo_med and edit_result.get("type") == "measurement":
                st.session_state["_ultimo_edit_med"] = edit_result
                _actualizar_medicion(st, edit_result, ratio_escala)
                st.rerun()
            value = None
        else:
            # Obtener coordenadas del clic
            value = streamlit_image_coordinates(
                img_final_visor,
                key=f"canvas_medicion_{st.session_state['widget_key']}",
                use_column_width="always",
            )

    # Capturar lógica de clic (solo en modo normal)
    if value:
        # Normalizar las coordenadas al sistema del visor interno
        rendered_w = int(value.get("width", img_final_visor.width) or img_final_visor.width)
        rendered_h = int(value.get("height", img_final_visor.height) or img_final_visor.height)

        scale_x = img_final_visor.width / rendered_w if rendered_w else 1.0
        scale_y = img_final_visor.height / rendered_h if rendered_h else 1.0
        point = (value["x"] * scale_x, value["y"] * scale_y)

        # Evitar duplicados por refresco del script sin remonte del componente
        if st.session_state.get("ultimo_click_medicion") != point:
            st.session_state["ultimo_click_medicion"] = point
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

            st.rerun()

    # Interfaz lateral para gestionar las medidas (panel lateral derecho)
    with contenedor_lista_medidas:

        # Toggle para modo edición
        hay_mediciones = bool(st.session_state["mediciones"])
        st.toggle(
            "Editar medidas",
            key="edit_mode_medicion",
            disabled=not hay_mediciones,
            help="Arrastra los extremos de las medidas para ajustar su posición.",
        )

        # Lista de mediciones guardadas
        if st.session_state["mediciones"]:

            if "med_selected_indices" not in st.session_state:
                st.session_state["med_selected_indices"] = []
            
            selected_indices = [
                i for i in st.session_state["med_selected_indices"]
                if 0 <= i < len(st.session_state["mediciones"])
            ]
            st.session_state["med_selected_indices"] = selected_indices
            sel_set = set(selected_indices)

            # Lista de diccionarios
            data_for_table = []
            for i, medida in enumerate(st.session_state["mediciones"]):
                data_for_table.append(
                    {
                        "Selección": i in sel_set,
                        "Etiqueta": medida["label"],
                        "Valor (mm)": round(medida["dist_mm"], 2),
                        "ID": i, # Guardar índice para saber cuál borrar/editar
                    }
                )

            # Editor de datos
            edited_df = st.data_editor(
                data_for_table,
                column_config={
                    "Selección": st.column_config.CheckboxColumn("Selección", default=False, width="small"),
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
                num_rows="fixed",
                key="editor_medidas", 
            )

            # SINCRONIZAR CAMBIOS (Detectar selección y ediciones en la tabla)
            new_selected = [row["ID"] for row in edited_df if row.get("Selección")]
            if sorted(new_selected) != sorted(selected_indices):
                st.session_state["med_selected_indices"] = new_selected
                st.rerun()

            # Detectar cambios de nombre (Etiqueta)
            cambios = False
            for row in edited_df:
                original_idx = row["ID"]
                if st.session_state["mediciones"][original_idx]["label"] != row["Etiqueta"]:
                    st.session_state["mediciones"][original_idx]["label"] = row["Etiqueta"]
                    cambios = True
            if cambios:
                st.rerun()

            # Botones para borrar
            col_a, col_b, col_c = st.columns([2, 1, 1])
            n_sel = len(selected_indices)
            
            with col_b:
                label_borrar = f"Borrar seleccionadas ({n_sel})" if n_sel > 1 else "Borrar seleccionada"
                if st.button(label_borrar, key="btn_borrar_med_seleccionadas", width='stretch', disabled=(n_sel == 0)):
                    for idx in sorted(selected_indices, reverse=True):
                        st.session_state["mediciones"].pop(idx)
                    st.session_state["med_selected_indices"] = []
                    st.session_state["widget_key"] += 1
                    st.rerun()

            with col_c:
                if st.button("Borrar todas", type="primary", width='stretch'):
                    st.session_state["mediciones"] = []
                    st.session_state["clicks_temp"] = []
                    st.session_state["ultimo_click_medicion"] = None
                    st.session_state["med_selected_indices"] = []
                    st.session_state["widget_key"] += 1
                    st.rerun()


# ---------------------------------------------
# -------------- MODO MÁSCARAS ----------------
# ---------------------------------------------
def render_mask_mode(st, image_file, contenedor_imagen, contenedor_info, contenedor_lista_medidas, ancho_visor: int) -> None:
    """Interfaz para el modo máscara."""

    if "mask_table_widget_key" not in st.session_state:
        st.session_state["mask_table_widget_key"] = 0

    st.session_state["_mask_needs_rerun"] = False

    n_mascaras = len(st.session_state.get("mascaras_generadas", []))
    selected_indices = [
        i for i in st.session_state.get("mask_selected_indices", [])
        if 0 <= i < n_mascaras
    ]
    st.session_state["mask_selected_indices"] = selected_indices

    # Índice único para operaciones que requieren una sola selección
    seleccion_indice = selected_indices[0] if len(selected_indices) == 1 else -1
    n_sel = len(selected_indices)

    current_refine_mode = bool(st.session_state.get("mask_refine_mode", False))
    prev_refine_mode = st.session_state.get("_prev_mask_refine_mode")

    if prev_refine_mode is None:
        st.session_state["_prev_mask_refine_mode"] = current_refine_mode

    # Auto-desactivar si n_sel != 1
    if n_sel != 1 and current_refine_mode:
        current_refine_mode = False
        st.session_state["mask_refine_mode"] = False

    # Detectar cambio en el estado del toggle (ya sea del usuario o automático)
    if prev_refine_mode is not None and current_refine_mode != prev_refine_mode:
        st.session_state["_prev_mask_refine_mode"] = current_refine_mode
        _clear_mask_prompts_state(st)
    elif prev_refine_mode is not None:
        st.session_state["_prev_mask_refine_mode"] = current_refine_mode

    if current_refine_mode:
        if n_sel == 1:
            st.session_state["mask_refine_index"] = seleccion_indice
    else:
        st.session_state["mask_refine_index"] = None

    # tipo se deriva de la pestaña activa y del sub-radio de puntos
    _tab = st.session_state.get("mask_tab_activa", "Caja")
    tipo = "Caja" if _tab == "Caja" else st.session_state.get("mask_prompt_subtipo", "Interior")

    # En modo máscaras priorizamos flujo rápido de prompts/cajas:
    # la edición interactiva solo se activa de forma explícita con toggle.
    if st.session_state.get("_prev_sel_edit") != seleccion_indice:
        st.session_state["mask_edit_mode_manual"] = False
    edit_mode_mask = bool(
        st.session_state.get("mask_edit_mode_manual", False)
        and seleccion_indice >= 0
    )

    # Resetear el último resultado de edición al cambiar de máscara (evita que el mismo
    # valor en otra máscara sea ignorado por la comparación de deduplicación)
    if st.session_state.get("_prev_sel_edit") != seleccion_indice:
        st.session_state["_prev_sel_edit"] = seleccion_indice
        st.session_state["_ultimo_edit_mask"] = None

    # --- Lógica para superposición de máscaras ---

    # Elegir qué imagen usar como base según la selección
    mascaras_generadas = st.session_state.get("mascaras_generadas", [])
    entrada_sel = mascaras_generadas[seleccion_indice] if seleccion_indice >= 0 else None

    img_orig_bytes = st.session_state.get("img_orig_bytes")
    def _get_orig_rgb():
        if img_orig_bytes:
            return Image.open(BytesIO(img_orig_bytes)).convert("RGB")
        return Image.open(image_file).convert("RGB")

    solo_contorno = st.session_state.get("mask_solo_contorno", False)

    # Si no hay máscaras seleccionadas, mostrar la imagen original
    if len(selected_indices) == 0:
        base_img = _get_orig_rgb()
    # Si hay una sola máscara seleccionada, mostrar la imagen superpuesta de esa máscara
    elif len(selected_indices) == 1 and not solo_contorno:
        e = mascaras_generadas[selected_indices[0]]
        base_img = e["img"].convert("RGB") if e.get("img") else _get_orig_rgb()
    # Si hay varias máscaras seleccionadas, superponerlas todas sobre la imagen original
    else:
        base_img = _get_orig_rgb().convert("RGBA")
        draw_overlay = ImageDraw.Draw(base_img)
        for ci, idx in enumerate(selected_indices):
            e = mascaras_generadas[idx]
            mask_bytes = e.get("mask_bytes")
            if not mask_bytes:
                continue
            mask_arr = np.array(Image.open(BytesIO(mask_bytes)).convert("L"))
            r, g, b, a_val = _OVERLAY_COLORS[ci % len(_OVERLAY_COLORS)]

            # Si el modo es solo contorno, dibujar la línea del contorno de la máscara
            if solo_contorno:
                contorno = e.get("contorno")
                if contorno is None:
                    res = obtener_contorno(mask_bytes)
                    if not res.get("error"):
                        contorno = res.get("contorno")
                        e["contorno"] = contorno
                    else:
                        e["contorno"] = []
                        contorno = None
                if contorno and len(contorno) > 1:
                    draw_overlay.line(contorno + [contorno[0]], fill=(r, g, b, 255), width=10)
            # Si no es solo contorno, superponer la máscara con transparencia
            else:
                overlay = Image.new("RGBA", base_img.size, (r, g, b, 0))
                alpha_arr = (mask_arr > 127).astype(np.uint8) * a_val
                overlay.putalpha(Image.fromarray(alpha_arr, "L"))
                base_img = Image.alpha_composite(base_img, overlay)
                draw_overlay = ImageDraw.Draw(base_img)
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

    # Barra de escala cartográfica
    draw_scalebar(img_visor, st.session_state.get("ratio"), ratio_escala)

    # Dibuja medidas o caja de la entrada seleccionada (solo en modo normal)
    if entrada_sel and not edit_mode_mask:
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

    # Key independiente para la caja: puede cambiar cuando se necesita reiniciar
    # el estado del canvas de arrastre.
    bbox_canvas_key = f"{st.session_state['mask_widget_key']}_{tipo}"
    # Key estable para prompts: evita remonte del componente en cada clic o
    # al seleccionar/deseleccionar filas de la tabla.
    prompt_canvas_key = f"mask_canvas_prompts_{st.session_state.get('mask_prompt_canvas_key', 0)}"

    # Instrucciones para el usuario
    with contenedor_info.container():

        with st.expander("Ver guía detallada", expanded=False):
            st.markdown(
                """
                Identifica las partes del trilobites y calcula sus medidas de forma automática o manual.

                **Segmentación automática:**
                - Calcula automáticamente las partes anatómicas pulsando el botón
                    **Generar máscaras automáticas**.
                - Alterna entre dos visualizaciones rápidas con los botones selectores:
                    - **Cefalón / tórax / pigidio**: división longitudinal (cabeza → cola).
                    - **Lóbulo axial / pleurales**: división transversal (izquierda → derecha).
                
                **Segmentación manual - Caja:**
                1. Haz clic y arrastra sobre la región de interés para definir la caja.
                3. Puedes modificarla o pulsar **Limpiar caja** para empezar de nuevo.
                2. Pulsa **Generar máscara** para obtener la segmentación y medidas.

                **Segmentación manual - Puntos:**
                1. Selecciona **Interior** para marcar zonas a incluir o **Exterior** para excluir.
                2. Haz clic sobre la imagen para añadir puntos interiores/exteriores.
                3. Usa **Deshacer último punto** o **Eliminar todos** para corregir los puntos.
                4. Pulsa **Generar máscara** para obtener la segmentación y medidas.

                **Revisión de resultados:**
                - Revisa en la tabla cada resultado con sus métricas principales.
                - Puedes seleccionar máscaras en la tabla para visualizarlas conjuntamente.
                - Selecciona una sola máscara para visualizar sus medidas principales.
                - Con una sola máscara seleccionada, activa **Editar medidas** para ajustar sus líneas de medición o 
                    **Editar máscara** para refinarla añadiendo nuevos prompts.
                """
            )

    with contenedor_imagen:
        if edit_mode_mask:
            # Construir datos de líneas y caja para el canvas interactivo
            mask_lines_visor = []
            boxes_visor = []
            if entrada_sel:
                medidas = entrada_sel.get("medidas") or {}
                la = medidas.get("linea_ancho", {})
                if la.get("p1") and la.get("p2"):
                    mask_lines_visor.append({
                        "mask_id": seleccion_indice,
                        "line_type": "ancho",
                        "label": "Ancho",
                        "p1": [la["p1"][0] * ratio_escala, la["p1"][1] * ratio_escala],
                        "p2": [la["p2"][0] * ratio_escala, la["p2"][1] * ratio_escala],
                    })
                la2 = medidas.get("linea_alto", {})
                if la2.get("p1") and la2.get("p2"):
                    mask_lines_visor.append({
                        "mask_id": seleccion_indice,
                        "line_type": "alto",
                        "label": "Alto",
                        "p1": [la2["p1"][0] * ratio_escala, la2["p1"][1] * ratio_escala],
                        "p2": [la2["p2"][0] * ratio_escala, la2["p2"][1] * ratio_escala],
                    })
            edit_result = _render_edit_canvas(
                img_visor, ancho_visor, alto_visor,
                canvas_key=f"mask_{seleccion_indice}",
                mask_lines=mask_lines_visor,
                boxes=[],
                ratio_escala=ratio_escala,
                px_mm=st.session_state.get("ratio", 1.0) or 1.0,
            )
            _ultimo_mask = st.session_state.get("_ultimo_edit_mask")
            if edit_result and edit_result != _ultimo_mask:
                st.session_state["_ultimo_edit_mask"] = edit_result
                if edit_result.get("type") == "mask_line":
                    _actualizar_linea_mascara(st, edit_result, ratio_escala)
                    st.session_state["mask_table_widget_key"] += 1
                st.rerun()
        elif tipo == "Caja":
            # Pasar la caja actual como dato separado (no pintarla en la imagen base)
            # para que bbox_canvas pueda mostrarla con handles editables
            current_box_visor = None
            if st.session_state.get("mask_box_canvas"):
                bx = st.session_state["mask_box_canvas"]
                current_box_visor = [
                    bx[0] * ratio_escala, bx[1] * ratio_escala,
                    bx[2] * ratio_escala, bx[3] * ratio_escala,
                ]

            # Canvas HTML interactivo: dibujar nueva caja o editar la existente
            coords = _render_bbox_canvas(
                st, img_visor, ancho_visor, alto_visor,
                canvas_key=bbox_canvas_key,
                current_box=current_box_visor,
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
                key=prompt_canvas_key,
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
                    if tipo == "Interior":
                        st.session_state["mask_prompts_positivos"].append(point_real)
                    else:
                        st.session_state["mask_prompts_negativos"].append(point_real)
                    st.session_state["mask_widget_key"] += 1
                    st.session_state["_mask_needs_rerun"] = True

    # Tabla con las máscaras generadas
    with contenedor_lista_medidas:
        
        tab_auto, tab_manual = st.tabs(["Segmentación automática", "Segmentación manual"])
        
        with tab_auto:
            # ── Segmentación automática de partes ────────────────────────────────
            st.info("Calcula automáticamente las partes anatómicas del trilobite a partir de su silueta completa.")
            col_auto_a = st.container()
            with col_auto_a:
                _auto_labels = {"Cefalón", "Tórax", "Pigidio", "Lóbulo pleural derecho", "Lóbulo axial", "Lóbulo pleural izquierdo"}
                _ya_generadas = any(m.get("label") in _auto_labels for m in st.session_state.get("mascaras_generadas", []))
                _confirmar = st.session_state.get("_confirmar_regen_auto", False)

                if _ya_generadas and _confirmar:
                    st.warning("¿Regenerar las máscaras automáticas? Las actuales se eliminarán de la tabla.")
                    col_ok, col_cancel = st.columns(2)
                    with col_ok:
                        _ok = st.button("Regenerar", type="primary", width='stretch')
                    with col_cancel:
                        if st.button("Cancelar", width='stretch'):
                            st.session_state["_confirmar_regen_auto"] = False
                            st.rerun()
                    if not _ok:
                        _ok = False
                else:
                    _ok = st.button("Generar máscaras automáticas", width='stretch', type="primary")
                    if _ok and _ya_generadas:
                        st.session_state["_confirmar_regen_auto"] = True
                        st.rerun()

                if _ok and (not _ya_generadas or _confirmar):
                    st.session_state["_confirmar_regen_auto"] = False
                    mask_trilo = st.session_state.get("mask_trilobite_bytes")
                    if not mask_trilo:
                        st.warning("Primero segmenta el trilobite completo.")
                    else:
                        # Eliminar las máscaras automáticas previas de mascaras_generadas
                        prev_long = st.session_state.get("auto_partes_indices_long", [])
                        prev_trans = st.session_state.get("auto_partes_indices_trans", [])
                        indices_a_borrar = set(prev_long + prev_trans)
                        if indices_a_borrar:
                            st.session_state["mascaras_generadas"] = [
                                m for i, m in enumerate(st.session_state["mascaras_generadas"])
                                if i not in indices_a_borrar
                            ]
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
                            st.session_state["auto_partes_vista"] = "Cefalón / tórax / pigidio"
                            st.session_state["_auto_partes_vista_prev"] = None
                            # Añadir las 6 partes a mascaras_generadas y registrar índices
                            _long_idx, _trans_idx = [], []
                            for grupo, bucket in [(_res["resultados_long"], _long_idx), (_res["resultados_trans"], _trans_idx)]:
                                for parte in grupo:
                                    if parte.get("img") is None:
                                        continue
                                    idx = len(st.session_state["mascaras_generadas"])
                                    bucket.append(idx)
                                    num = idx + 1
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
                            st.session_state["auto_partes_indices_long"] = _long_idx
                            st.session_state["auto_partes_indices_trans"] = _trans_idx
                            st.session_state["mask_widget_key"] += 1
                            st.rerun()

            if st.session_state.get("auto_partes_resultado"):
                st.radio(
                    "Visualización rápida",
                    ["Cefalón / tórax / pigidio", "Lóbulo axial / pleurales", "Deseleccionar"],
                    horizontal=True,
                    key="auto_partes_vista",
                )
                _vista_nueva = st.session_state.get("auto_partes_vista")
                _vista_prev  = st.session_state.get("_auto_partes_vista_prev")
                if _vista_nueva != _vista_prev:
                    st.session_state["_auto_partes_vista_prev"] = _vista_nueva
                    if _vista_nueva == "Cefalón / tórax / pigidio":
                        st.session_state["mask_selected_indices"] = list(st.session_state.get("auto_partes_indices_long", []))
                    elif _vista_nueva == "Lóbulo axial / pleurales":
                        st.session_state["mask_selected_indices"] = list(st.session_state.get("auto_partes_indices_trans", []))
                    else:
                        st.session_state["mask_selected_indices"] = []
                    st.rerun()

        with tab_manual:
            # El modo de refinado de máscara sigue el toggle; la selección se valida al ejecutar
            refine_mode = bool(st.session_state.get("mask_refine_mode", False))

            if st.session_state.get("mask_tab_activa", "Caja") == "Caja":
                st.info("**Caja:** haz clic y arrastra sobre la región de interés. Al terminar, pulsa el botón **Generar máscara**.")
            else:
                st.info("**Puntos:** haz clic para añadir puntos de interior (incluir) o de exterior (excluir). Al terminar, pulsa el botón **Generar máscara**.")

            # ── Selector de modo: Puntos | Caja ──────────────────────────────────
            col_sel_1, col_sel_2 = st.columns([3, 1])
            with col_sel_1:
                st.radio(
                    "Tipo de prompt para el siguiente clic",
                    ["Caja", "Puntos"],
                    horizontal=True,
                    key="mask_tab_activa",
                )
            with col_sel_2:
                st.toggle(
                    "Editar máscara",
                    key="mask_refine_mode",
                    disabled=(n_sel != 1),
                    help="Activar para refinar una única máscara seleccionada con nuevos prompts. Desactiva para seguir añadiendo cajas/prompts."
                )

            if st.session_state.get("mask_tab_activa", "Caja") == "Puntos":
                # Sub-selector Interior / Exterior
                st.radio(
                    "Tipo de punto",
                    ["Interior", "Exterior"],
                    horizontal=True,
                    key="mask_prompt_subtipo",
                )

                col_a, col_b, col_c = st.columns(3)

                with col_a:
                    label_generar = "Refinar máscara" if refine_mode else "Generar máscara"
                    if st.button(label_generar, type="primary", width='stretch', key="btn_gen_puntos"):
                        positivos = st.session_state.get("mask_prompts_positivos", [])
                        negativos = st.session_state.get("mask_prompts_negativos", [])
                        if not positivos and not negativos:
                            st.warning("Añade al menos un punto antes de generar.")
                        else:
                            if refine_mode:
                                refine_idx = st.session_state.get("mask_refine_index")
                                entrada_ref = mascaras_generadas[refine_idx] if refine_idx is not None else None
                                mask_ref_bytes = entrada_ref.get("mask_bytes") if entrada_ref else None
                                if refine_idx is None:
                                    st.warning("Selecciona una única máscara para refinar.")
                                elif not mask_ref_bytes:
                                    st.warning("La máscara seleccionada no está disponible para refinar.")
                                else:
                                    with st.spinner("Refinando máscara..."):
                                        _generar_mascara(
                                            st,
                                            image_file,
                                            positivos,
                                            negativos,
                                            None,
                                            actualizar_indice=refine_idx,
                                            mask_ref_bytes=mask_ref_bytes,
                                        )
                                    st.rerun()
                            else:
                                with st.spinner("Generando máscara..."):
                                    _generar_mascara(st, image_file, positivos, negativos, None, actualizar_indice=None)
                                st.rerun()

                with col_b:
                    if st.button("Deshacer último punto", width='stretch', key="btn_undo_puntos"):
                        subtipo = st.session_state.get("mask_prompt_subtipo", "Interior")
                        changed = False
                        if subtipo == "Interior" and st.session_state.get("mask_prompts_positivos"):
                            st.session_state["mask_prompts_positivos"].pop()
                            changed = True
                        elif subtipo == "Exterior" and st.session_state.get("mask_prompts_negativos"):
                            st.session_state["mask_prompts_negativos"].pop()
                            changed = True
                        if changed:
                            st.session_state["mask_widget_key"] += 1
                            st.rerun()

                with col_c:
                    if st.button("Eliminar todos", width='stretch', key="btn_clear_puntos"):
                        st.session_state["mask_prompts_positivos"] = []
                        st.session_state["mask_prompts_negativos"] = []
                        st.session_state["ultimo_click_mascara"] = None
                        st.session_state["mask_prompt_canvas_key"] = st.session_state.get("mask_prompt_canvas_key", 0) + 1
                        st.session_state["mask_widget_key"] += 1
                        st.rerun()

            else:  # Caja
                col_a, col_b = st.columns(2)

                with col_a:
                    label_generar = "Refinar máscara" if refine_mode else "Generar máscara"
                    if st.button(label_generar, type="primary", width='stretch', key="btn_gen_caja"):
                        box = st.session_state.get("mask_box_canvas")
                        if box is None:
                            st.warning("Dibuja una caja sobre la imagen antes de generar.")
                        else:
                            if refine_mode:
                                refine_idx = st.session_state.get("mask_refine_index")
                                entrada_ref = mascaras_generadas[refine_idx] if refine_idx is not None else None
                                mask_ref_bytes = entrada_ref.get("mask_bytes") if entrada_ref else None
                                if refine_idx is None:
                                    st.warning("Selecciona una única máscara para refinar.")
                                elif not mask_ref_bytes:
                                    st.warning("La máscara seleccionada no está disponible para refinar.")
                                else:
                                    with st.spinner("Refinando máscara..."):
                                        _generar_mascara(
                                            st,
                                            image_file,
                                            [],
                                            [],
                                            box,
                                            actualizar_indice=refine_idx,
                                            mask_ref_bytes=mask_ref_bytes,
                                        )
                                    st.session_state["mask_box_canvas"] = None
                                    st.rerun()
                            else:
                                with st.spinner("Generando máscara..."):
                                    _generar_mascara(st, image_file, [], [], box, actualizar_indice=None)
                                st.session_state["mask_box_canvas"] = None
                                st.rerun()

                with col_b:
                    if st.button("Limpiar caja", width='stretch', key="btn_clear_caja"):
                        st.session_state["mask_box_clicks"] = []
                        st.session_state["mask_box_canvas"] = None
                        st.session_state["mask_widget_key"] += 1
                        st.rerun()

        # Mostrar tabla de máscaras/cajas generadas
        if st.session_state.get("mascaras_generadas"):
            col_edit, col_contorno, col_sel_all, col_desel_all = st.columns(4)
            
            with col_contorno:
                solo_contorno_check = st.toggle(
                    "Mostrar contorno",
                    value=st.session_state.get("mask_solo_contorno", False),
                    key="chk_solo_contorno",
                    disabled=(len(selected_indices) == 0),
                )
                if solo_contorno_check != st.session_state.get("mask_solo_contorno", False):
                    st.session_state["mask_solo_contorno"] = solo_contorno_check
                    st.rerun()

            with col_edit:
                st.toggle(
                    "Editar medidas",
                    key="mask_edit_mode_manual",
                    disabled=(seleccion_indice < 0),
                    help=(
                        "Activar para modificar líneas de medición de una única máscara seleccionada. Los valores se recalculan automáticamente. Desactiva para seguir añadiendo cajas/prompts."
                    ),
                )

            with col_sel_all:
                if st.button("☑ Seleccionar todas", width='stretch'):
                    n = len(st.session_state["mascaras_generadas"])
                    selected_indices = list(range(n))
                    st.session_state["mask_selected_indices"] = selected_indices
                    st.rerun()

            with col_desel_all:
                if st.button("☐ Deseleccionar todas", width='stretch', disabled=len(selected_indices) == 0):
                    selected_indices = []
                    st.session_state["mask_selected_indices"] = selected_indices
                    st.rerun()

            # Construir datos para el editor con columna checkbox de selección.
            # Key estable para evitar parpadeo visual en cada cambio
            sel_set = set(selected_indices)
            rows_data = []
            for i, m in enumerate(st.session_state["mascaras_generadas"]):
                medidas = m.get("medidas") or {}
                rows_data.append({
                    "Selección": i in sel_set,
                    "Etiqueta": m["label"],
                    "Ancho (mm)": medidas.get("ancho_mm", "") or "",
                    "Alto (mm)": medidas.get("alto_mm", "") or "",
                    "Área (mm²)": medidas.get("area_mm2", "") or "",
                    "Perímetro (mm)": medidas.get("perimetro_mm", "") or "",
                })

            editor_key = f"mask_data_editor_{st.session_state['mask_table_widget_key']}"
            edited_df = st.data_editor(
                pd.DataFrame(rows_data),
                hide_index=True,
                key=editor_key,
                column_config={
                    "Selección": st.column_config.CheckboxColumn("Selección", default=False, width="small"),
                    "Etiqueta": st.column_config.TextColumn("Etiqueta", disabled=True),
                    "Ancho (mm)": st.column_config.TextColumn("Ancho (mm)", disabled=True),
                    "Alto (mm)": st.column_config.TextColumn("Alto (mm)", disabled=True),
                    "Área (mm²)": st.column_config.TextColumn("Área (mm²)", disabled=True),
                    "Perímetro (mm)": st.column_config.TextColumn("Perímetro (mm)", disabled=True),
                },
                width='stretch',
            )

            # Sincronizar checkboxes: session state y redibujar la imagen
            new_selected = [i for i, v in enumerate(edited_df["Selección"]) if v]
            if sorted(new_selected) != sorted(selected_indices):
                selected_indices = new_selected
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

                with st.popover("Exportar", width='stretch'):
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    writer.writerow(["tipo", "etiqueta", "ancho_mm", "alto_mm", "area_mm2", "perimetro_mm", "dist_mm"])
                    for m in mascaras:
                        med = m.get("medidas") or {}
                        writer.writerow([
                            "mascara",
                            m.get("label", ""),
                            med.get("ancho_mm", ""),
                            med.get("alto_mm", ""),
                            med.get("area_mm2", ""),
                            med.get("perimetro_mm", ""),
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
                                "area_mm2": (m.get("medidas") or {}).get("area_mm2"),
                                "perimetro_mm": (m.get("medidas") or {}).get("perimetro_mm"),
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
                        width='stretch',
                    )
                    st.download_button(
                        label="Descargar JSON",
                        data=json.dumps(export, ensure_ascii=False, indent=2).encode("utf-8"),
                        file_name=f"{nombre_base}_{timestamp}.json",
                        mime="application/json",
                        width='stretch',
                    )

            # Editar etiqueta y toggle de edición solo cuando hay exactamente una máscara seleccionada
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
                    width='stretch',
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
                if st.button("Borrar todas", type="primary", key="btn_borrar_mascaras", width='stretch'):
                    st.session_state["mascaras_generadas"] = []
                    st.session_state["mask_prompts_positivos"] = []
                    st.session_state["mask_prompts_negativos"] = []
                    st.session_state["mask_box_clicks"] = []
                    st.session_state["mask_box_canvas"] = None
                    st.session_state["ultimo_click_mascara"] = None
                    st.session_state["mask_prompt_canvas_key"] = st.session_state.get("mask_prompt_canvas_key", 0) + 1
                    st.session_state["mask_selected_indices"] = []
                    st.session_state["mask_table_widget_key"] += 1
                    st.rerun()

    # Rerun at the end of the script if requested, so that widgets are fully processed
    if st.session_state.get("_mask_needs_rerun"):
        st.session_state["_mask_needs_rerun"] = False
        st.rerun()
