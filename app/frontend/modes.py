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
from src.segmentacion.seg_partes.auto_partes import (
    COLORS_LONG, COLORS_TRANS,
    SPLITS_LONG, LABELS_LONG,
    compute_pca_axes,
)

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

def _inferir_etiqueta_por_mascara(mask_result_bytes, mask_trilobite_bytes):
    """
    Infiere el nombre anatómico aplicando las reglas de scoring de
    v3_composicion_partes.ipynb: calcula una puntuación para cada parte
    anatómica posible y devuelve la etiqueta con mayor score.

    Criterios (adaptados de select_cephalon_candidate, select_torso_candidate,
    select_axial_candidate_v3 y select_pleural_candidate del notebook v3):

    - Cefalón:      posición anterior, forma semicircular (ancho > largo en eje PCA),
                    área ~12% del cuerpo, toca borde.
    - Tórax:        posición central (~pos_long 0.58), área grande (~35%), toca borde.
    - Pigidio:      posición posterior (pos_long > 0.60), área pequeña (~5%),
                    forma semicircular.
    - Lóbulo axial: muy elongado en eje longitudinal (slender > 1.2), centrado
                    lateralmente, pos_long 0.18–0.92.
    - Pleural izq./der.: lateral (perp_proj < 0 / > 0), forma vertical, toca
                    borde, rel_area > 3.5%, pos_long 0.18–0.92.

    Devuelve un string con el label, o None si no se puede inferir.
    """
    print(f"[DEBUG etiqueta] llamada: mask_result={bool(mask_result_bytes)} mask_trilo={bool(mask_trilobite_bytes)}")
    if not mask_trilobite_bytes or not mask_result_bytes:
        print("[DEBUG etiqueta] → None por falta de bytes")
        return None
    try:
        # ── 1) Cargar máscaras ───────────────────────────────────────────────
        body_arr = np.array(Image.open(BytesIO(mask_trilobite_bytes)).convert("L"))
        body_bool = body_arr > 127
        if not body_bool.any():
            return None

        res_arr = np.array(Image.open(BytesIO(mask_result_bytes)).convert("L"))
        res_bool = res_arr > 127
        if not res_bool.any():
            return None

        # ── 2) Eje PCA del cuerpo — usa compute_pca_axes de auto_partes ────────
        # Garantiza la misma orientación que la segmentación automática:
        # cefalón en pmin, eje perpendicular apuntando a la derecha.
        center, axis, perp_raw = compute_pca_axes(body_bool)
        # compute_pca_axes ya orienta axis (cefalón en pmin), pero NO fija perp.
        # Lo orientamos hacia la derecha para que izq/der sean consistentes.
        perp = perp_raw.copy()
        if perp[0] < 0:
            perp = -perp

        ys_b, xs_b = np.where(body_bool)
        coords_b = np.column_stack([xs_b, ys_b]).astype(float)
        proj_b = (coords_b - center) @ axis
        pmin, pmax = float(proj_b.min()), float(proj_b.max())
        p_range = pmax - pmin + 1e-8

        # ── 3) Geometría de la máscara SAM ──────────────────────────────────
        ys_r, xs_r = np.where(res_bool)
        coords_r = np.column_stack([xs_r, ys_r]).astype(float)
        ctr = coords_r.mean(axis=0)

        # Posición longitudinal del centroide [0=cefalón, 1=pigidio]
        pos_long = float(np.clip(((ctr - center) @ axis - pmin) / p_range, 0.0, 1.0))

        # Proyección lateral del centroide (negativo=izq, positivo=der)
        perp_proj = float((ctr - center) @ perp)

        # Elongación en el eje corporal
        proj_along  = (coords_r - center) @ axis
        proj_perp_r = (coords_r - center) @ perp
        std_along = float(np.std(proj_along)) + 1e-6
        std_perp  = float(np.std(proj_perp_r)) + 1e-6
        slender   = std_along / std_perp           # >1 → alargado longitudinalmente

        extent_along = float(proj_along.max() - proj_along.min()) + 1e-6
        extent_perp  = float(proj_perp_r.max() - proj_perp_r.min())
        width_ratio  = extent_perp / extent_along  # >1 → más ancho que largo (semicircular)

        # Área relativa al cuerpo
        body_area = float(body_bool.sum())
        mask_area = float(res_bool.sum())
        rel_area  = mask_area / (body_area + 1e-8)

        # Contacto con el borde del cuerpo (erosión sin cv2)
        H, W = body_bool.shape
        pad = np.pad(body_bool, 1, constant_values=False)
        border = np.zeros_like(body_bool, dtype=bool)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            border |= ~pad[1+dy:1+dy+H, 1+dx:1+dx+W]
        body_border = body_bool & border
        edge_touch  = float((res_bool & body_border).sum()) / (mask_area + 1e-8)

        # Caja envolvente de la máscara (para verticality de pleurales)
        mask_w = int(xs_r.max() - xs_r.min() + 1)
        mask_h = int(ys_r.max() - ys_r.min() + 1)

        # Fracción del ancho transversal del cuerpo que cubre la máscara [0, 1]
        # Diferencia clave tórax (ancho) vs axial (estrecho)
        proj_body_perp_full = (coords_b - center) @ perp
        body_perp_range = float(proj_body_perp_full.max() - proj_body_perp_full.min()) + 1e-8
        mask_width_frac = (proj_perp_r.max() - proj_perp_r.min()) / body_perp_range

        # ── 4) Lateralidad normalizada ───────────────────────────────────────
        # Posición del centroide de la máscara relativa al semiancho del cuerpo
        # en el eje perpendicular. 0 = centro exacto, 1 = borde exterior del cuerpo.
        proj_body_perp = (coords_b - center) @ perp
        body_perp_half = max(float(proj_body_perp.max()), abs(float(proj_body_perp.min()))) + 1e-8
        lateral_norm   = abs(perp_proj) / body_perp_half  # [0, 1]

        # ── 5) Scoring por etiqueta — reglas exactas de v3_composicion_partes.ipynb ──
        # score_total de SAM sustituido por NEUTRAL=0.7 (rango típico SAM: 0.7–0.95)
        NEUTRAL = 0.7
        scores: dict = {}

        # --- Cefalón (select_cephalon_candidate de v3) ---
        # Filtros: anterior (pos_long ≤ 0.70) y área mínima
        if pos_long <= 0.70 and rel_area >= 0.015:
            ant_bonus   = float(np.clip(1.0 - pos_long / 0.62, 0.0, 1.0))
            area_bonus  = max(0.0, 1.0 - abs(rel_area - 0.12) / 0.18)
            edge_bonus  = float(np.clip(edge_touch / 0.12, 0.0, 1.0))
            width_bonus = float(np.clip((width_ratio - 0.8) / 1.2, 0.0, 1.0))
            sc = (0.40 * NEUTRAL + 0.25 * ant_bonus + 0.20 * width_bonus
                  + 0.10 * edge_bonus + 0.05 * area_bonus)
            if sc >= 0.30:
                scores["Cefalón"] = float(np.clip(sc, 0.0, 1.0))

        # --- Tórax (refuerzo anti-confusión con axial/pleurales) ---
        # Esperamos tórax céntrico, relativamente ancho y no excesivamente "fino".
        if lateral_norm <= 0.55 and mask_width_frac >= 0.28:
            band_t         = max(0.0, 1.0 - abs(pos_long - 0.58) / 0.33)
            area_bonus_t   = max(0.0, 1.0 - abs(rel_area - 0.35) / 0.35)
            edge_clip_t    = float(np.clip(edge_touch / 0.12, 0.0, 1.0))
            center_bonus_t = float(np.clip(1.0 - lateral_norm / 0.35, 0.0, 1.0))
            width_bonus_t  = float(np.clip((mask_width_frac - 0.35) / 0.45, 0.0, 1.0))
            stout_bonus_t  = float(np.clip((2.6 - slender) / 1.8, 0.0, 1.0))
            sc_torax = (
                0.34 * NEUTRAL
                + 0.16 * band_t
                + 0.16 * area_bonus_t
                + 0.12 * edge_clip_t
                + 0.10 * center_bonus_t
                + 0.08 * width_bonus_t
                + 0.04 * stout_bonus_t
            )
            scores["Tórax"] = float(np.clip(sc_torax, 0.0, 1.0))

        # --- Pigidio (simétrico al cefalón, zona posterior) ---
        if pos_long >= 0.30 and rel_area >= 0.005:
            post_bonus    = float(np.clip((pos_long - 0.60) / 0.32, 0.0, 1.0))
            area_bonus_p  = max(0.0, 1.0 - abs(rel_area - 0.05) / 0.10)
            width_bonus_p = float(np.clip((width_ratio - 0.8) / 1.2, 0.0, 1.0))
            edge_bonus_p  = float(np.clip(edge_touch / 0.12, 0.0, 1.0))
            sc_pig = (0.40 * NEUTRAL + 0.25 * post_bonus + 0.20 * width_bonus_p
                      + 0.10 * edge_bonus_p + 0.05 * area_bonus_p)
            scores["Pigidio"] = float(np.clip(sc_pig, 0.0, 1.0))

        # --- Lóbulo axial (más estrecho y alargado que tórax) ---
        if 0.18 <= pos_long <= 0.92 and lateral_norm <= 0.38:
            shape_bonus  = float(np.clip((slender - 1.2) / 3.0, 0.0, 1.0))
            lateral_px   = abs((ctr[0] - center[0]) / (float(W) + 1e-8))
            center_bonus = float(np.clip(1.0 - lateral_px / 0.20, 0.0, 1.0))
            narrow_bonus_ax = float(np.clip((0.55 - mask_width_frac) / 0.35, 0.0, 1.0))
            sc_axial = (
                0.34 * NEUTRAL
                + 0.28 * center_bonus
                + 0.24 * shape_bonus
                + 0.14 * narrow_bonus_ax
            )
            scores["Lóbulo axial"] = float(np.clip(sc_axial, 0.0, 1.0))

        # --- Pleurales (refuerzo lateral vs tórax) ---
        # Relax: permitir pleurales algo más pequeños y con lateralidad moderada.
        if rel_area >= 0.020 and 0.15 <= pos_long <= 0.95 and lateral_norm >= 0.14:
            verticality    = float(np.clip((mask_h / (mask_w + 1e-8) - 0.9) / 2.2, 0.0, 1.0))
            edge_bonus_pl  = float(np.clip(edge_touch / 0.20, 0.0, 1.0))
            lateral_bonus  = float(np.clip((lateral_norm - 0.18) / 0.45, 0.0, 1.0))
            narrow_bonus   = float(np.clip((0.62 - mask_width_frac) / 0.42, 0.0, 1.0))
            sc_pl = float(np.clip(
                0.30 * NEUTRAL
                + 0.20 * verticality
                + 0.16 * edge_bonus_pl
                + 0.24 * lateral_bonus
                + 0.10 * narrow_bonus,
                0.0, 1.0,
            ))
            if perp_proj < 0:
                scores["Pleural izq."] = sc_pl
            else:
                scores["Pleural der."] = sc_pl

        print(f"[DEBUG etiqueta] pos_long={pos_long:.3f} rel_area={rel_area:.3f} "
              f"width_ratio={width_ratio:.2f} slender={slender:.2f} "
              f"mask_width_frac={mask_width_frac:.2f} lateral_norm={lateral_norm:.2f} "
              f"edge_touch={edge_touch:.3f}")
        print(f"[DEBUG etiqueta] scores={scores}")

        if not scores:
            print("[DEBUG etiqueta] → sin scores, Máscara X")
            return None

        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_label, best_score = ordered[0]
        second_score = ordered[1][1] if len(ordered) > 1 else 0.0
        margin = best_score - second_score

        # Filtro de confianza base.
        MIN_CONFIDENCE = 0.53
        MIN_MARGIN = 0.04
        # Para pleurales permitimos un umbral algo más flexible porque suelen
        # ser regiones más finas e irregulares (scores algo más bajos).
        if best_label in {"Pleural izq.", "Pleural der."}:
            MIN_CONFIDENCE = 0.48
            MIN_MARGIN = 0.02
        print(
            f"[DEBUG etiqueta] best={best_label}:{best_score:.3f} "
            f"second={second_score:.3f} margin={margin:.3f}"
        )
        if best_score < MIN_CONFIDENCE:
            print(f"[DEBUG etiqueta] → mejor score {best_score:.3f} < {MIN_CONFIDENCE}, Máscara X")
            return None
        if margin < MIN_MARGIN:
            print(f"[DEBUG etiqueta] → margen {margin:.3f} < {MIN_MARGIN}, Máscara X")
            return None

        print(f"[DEBUG etiqueta] → {best_label} ({best_score:.3f})")
        return best_label
    except Exception:
        import traceback; traceback.print_exc()
        return None


def _generar_mascara(st, image_file, positivos, negativos, box, actualizar_indice=None):
    """
    Llama al backend para generar una máscara y la guarda en el estado.
    Si actualizar_indice no es None, actualiza la entrada existente en vez de crear una nueva.
    """
    print(f"[DEBUG _generar_mascara] actualizar_indice={actualizar_indice} box={box is not None} pos={len(positivos)} neg={len(negativos)}")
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
        etiqueta_inferida = _inferir_etiqueta_por_mascara(
            result.get("mask_bytes"),
            st.session_state.get("mask_trilobite_bytes"),
        )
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
