import math
import sys
import base64
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

# Asegurar que el directorio raíz del proyecto esté en sys.path para importar módulos correctamente
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from app.frontend.api_client import (
    procesar_regla,
    refinar_mascara,
    segmentar_mascaras_posibles,
    segmentar_trilobite,
)
from app.frontend.config import ANCHO_VISOR
from app.frontend.rendering import (
    build_mask_candidates_viewer_image,
    build_mask_viewer_image,
    build_viewer_image,
)
from app.frontend.state import init_state, reset_state


def _reset_mask_mode_state() -> None:
    st.session_state["mascaras_candidatas"] = []
    st.session_state["mascara_seleccionada_id"] = None
    st.session_state["prompts_positivos"] = []
    st.session_state["prompts_negativos"] = []
    st.session_state["ultimo_click_mascara"] = None
    st.session_state["ultimo_click_mascara_real"] = None
    st.session_state["mask_widget_key"] = 0
    st.session_state["auto_mascaras_intentadas"] = False
    st.session_state["modo_click_mascara"] = "Mixto (recomendado)"
    st.session_state["historial_estado_partes"] = []


def _get_selected_mask() -> Optional[Dict[str, object]]:
    selected_id = st.session_state.get("mascara_seleccionada_id")
    for mask in st.session_state.get("mascaras_candidatas", []):
        if mask.get("id") == selected_id:
            return mask
    return None


def _replace_selected_mask(mask_refinada: Dict[str, object]) -> None:
    selected_id = st.session_state.get("mascara_seleccionada_id")
    masks = st.session_state.get("mascaras_candidatas", [])
    for idx, mask in enumerate(masks):
        if mask.get("id") == selected_id:
            if "estado_parte" not in mask_refinada:
                mask_refinada["estado_parte"] = mask.get("estado_parte", "Sin revisar")
            if "prompts_pos_count" not in mask_refinada:
                mask_refinada["prompts_pos_count"] = mask.get("prompts_pos_count", 0)
            if "prompts_neg_count" not in mask_refinada:
                mask_refinada["prompts_neg_count"] = mask.get("prompts_neg_count", 0)
            masks[idx] = mask_refinada
            return


def _prepare_mask_items(masks: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Normaliza metadatos de máscaras para UI (estado de parte y contadores)."""
    prepared: List[Dict[str, object]] = []
    for mask in masks:
        if "parte_tipo" not in mask:
            mask["parte_tipo"] = "Sin asignar"
        if "estado_parte" not in mask:
            mask["estado_parte"] = "Sin revisar"
        if "prompts_pos_count" not in mask:
            mask["prompts_pos_count"] = 0
        if "prompts_neg_count" not in mask:
            mask["prompts_neg_count"] = 0
        prepared.append(mask)
    return prepared


def _build_base_image_for_mask_mode() -> Image.Image:
    if st.session_state.get("img_regla_bytes"):
        return Image.open(BytesIO(st.session_state["img_regla_bytes"])).convert("RGB")
    return st.session_state["img_final"].convert("RGB")


def _decode_mask_for_hit_test(
    mask_base64: Optional[str], image_size: Tuple[int, int]
) -> Optional[np.ndarray]:
    if not mask_base64:
        return None
    try:
        raw = base64.b64decode(mask_base64)
        mask = Image.open(BytesIO(raw)).convert("L")
        if mask.size != image_size:
            mask = mask.resize(image_size, resample=Image.Resampling.NEAREST)
        return np.array(mask) > 127
    except Exception:
        return None


def _pick_mask_id_from_point(
    masks: List[Dict[str, object]],
    point_real: Tuple[float, float],
    image_size: Tuple[int, int],
) -> Optional[str]:
    x = int(round(point_real[0]))
    y = int(round(point_real[1]))
    w, h = image_size
    if x < 0 or y < 0 or x >= w or y >= h:
        return None

    hits: List[Tuple[int, str]] = []
    for mask in masks:
        mask_id = str(mask.get("id", ""))
        mask_arr = _decode_mask_for_hit_test(mask.get("mascara"), image_size)
        if mask_arr is None:
            continue
        if mask_arr[y, x]:
            area = int(mask.get("area_px", int(np.count_nonzero(mask_arr))))
            hits.append((area, mask_id))

    if not hits:
        return None

    # Si varias máscaras se solapan en el clic, priorizamos la más pequeña
    # para facilitar elegir regiones locales.
    hits.sort(key=lambda item: item[0])
    return hits[0][1]


def _render_medicion_mode(contenedor_imagen, contenedor_info, contenedor_lista_medidas) -> None:
    # --- Modo Interactivo (Medición) ---
    original = st.session_state["img_final"]
    img_final_visor, ratio_escala, _ = build_viewer_image(
        original,
        st.session_state["mediciones"],
        st.session_state["clicks_temp"],
        ANCHO_VISOR,
        st.session_state["ratio"],
        st.session_state["escala_ref"],
    )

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
            data_for_table = []
            for i, medida in enumerate(st.session_state["mediciones"]):
                data_for_table.append(
                    {
                        "Etiqueta": medida["label"],
                        "Valor (mm)": round(medida["dist_mm"], 2),
                        "ID": i,
                    }
                )

            # Editor de datos
            edited_df = st.data_editor(
                data_for_table,
                column_config={
                    "ID": None,
                    "Etiqueta": st.column_config.TextColumn(
                        "Etiqueta",
                        help="Haz doble clic para editar el nombre",
                        required=True,
                    ),
                    "Valor (mm)": st.column_config.NumberColumn(
                        "Valor (mm)",
                        format="%.2f",
                        disabled=True,
                    ),
                },
                disabled=["Valor (mm)"],
                hide_index=True,
                num_rows="dynamic",
                key="editor_medidas",
            )

            # SINCRONIZAR CAMBIOS (Detectar ediciones o borrados en la tabla)
            # Detectar filas borradas
            if len(edited_df) < len(st.session_state["mediciones"]):
                ids_restantes = [row["ID"] for row in edited_df]
                st.session_state["mediciones"] = [
                    st.session_state["mediciones"][i] for i in ids_restantes
                ]
                st.rerun()

            # Detectar cambios de nombre (Etiqueta)
            elif len(edited_df) == len(st.session_state["mediciones"]):
                cambios = False
                for row in edited_df:
                    original_idx = row["ID"]
                    if st.session_state["mediciones"][original_idx]["label"] != row["Etiqueta"]:
                        st.session_state["mediciones"][original_idx]["label"] = row["Etiqueta"]
                        cambios = True
                if cambios:
                    st.rerun()

            # Botón para borrar todo
            if st.button("Borrar todas", type="primary"):
                st.session_state["mediciones"] = []
                st.rerun()


def _render_mask_mode(image_file, contenedor_imagen, contenedor_info, contenedor_lista_medidas) -> None:
    if (
        not st.session_state.get("mascaras_candidatas")
        and not st.session_state.get("auto_mascaras_intentadas", False)
        and st.session_state.get("img_regla_bytes")
    ):
        st.session_state["auto_mascaras_intentadas"] = True
        with contenedor_info.spinner("Buscando máscaras candidatas iniciales..."):
            result = segmentar_mascaras_posibles(
                image_file,
                st.session_state["img_regla_bytes"],
                max_mascaras=8,
            )
        if result.get("error"):
            if "Modelo SAM inicializ" in str(result.get("error")):
                # Permite reintentar automáticamente cuando haya un nuevo rerun.
                st.session_state["auto_mascaras_intentadas"] = False
        else:
            masks = result.get("mascaras", [])
            if masks:
                st.session_state["mascaras_candidatas"] = _prepare_mask_items(masks)
                st.session_state["mascara_seleccionada_id"] = masks[0]["id"]
                st.session_state["mask_widget_key"] += 1
                st.rerun()

    base_image = _build_base_image_for_mask_mode()
    masks = st.session_state.get("mascaras_candidatas", [])
    selected_mask = _get_selected_mask()
    selected_mask_base64 = selected_mask.get("mascara") if selected_mask else None

    if masks:
        try:
            img_mask_visor, ratio_escala, _ = build_mask_candidates_viewer_image(
                base_image,
                masks,
                st.session_state.get("mascara_seleccionada_id"),
                st.session_state["prompts_positivos"],
                st.session_state["prompts_negativos"],
                st.session_state.get("ultimo_click_mascara_real"),
                ANCHO_VISOR,
            )
        except TypeError:
            # Compatibilidad temporal si Streamlit tiene cargada una firma antigua (sin ultimo_click_real).
            img_mask_visor, ratio_escala, _ = build_mask_candidates_viewer_image(
                base_image,
                masks,
                st.session_state.get("mascara_seleccionada_id"),
                st.session_state["prompts_positivos"],
                st.session_state["prompts_negativos"],
                ANCHO_VISOR,
            )
    else:
        try:
            img_mask_visor, ratio_escala, _ = build_mask_viewer_image(
                base_image,
                selected_mask_base64,
                st.session_state["prompts_positivos"],
                st.session_state["prompts_negativos"],
                st.session_state.get("ultimo_click_mascara_real"),
                ANCHO_VISOR,
            )
        except TypeError:
            # Compatibilidad temporal si Streamlit tiene cargada una firma antigua (sin ultimo_click_real).
            img_mask_visor, ratio_escala, _ = build_mask_viewer_image(
                base_image,
                selected_mask_base64,
                st.session_state["prompts_positivos"],
                st.session_state["prompts_negativos"],
                ANCHO_VISOR,
            )

    contenedor_info.info(
        """
        **Modo Máscaras (Human in the Loop):**
        1. Pulsa **Mostrar máscaras posibles** para generar candidatas etiquetadas.
        2. Puedes seleccionar máscara por **lista** o por **clic en color** (azul/verde/rojo...).
        3. Elige tipo de prompt (**Positivo** o **Negativo**): cada clic **selecciona + guarda prompt** en una acción.
        4. Pulsa **Rehacer máscara con prompts** para refinar la máscara seleccionada.
        """
    )

    with contenedor_imagen:
        value = streamlit_image_coordinates(
            img_mask_visor,
            key=f"mask_canvas_{st.session_state['mask_widget_key']}",
            width=ANCHO_VISOR,
        )

    if value:
        point_visor = (value["x"], value["y"])
        if st.session_state["ultimo_click_mascara"] != point_visor:
            st.session_state["ultimo_click_mascara"] = point_visor
            point_real = (point_visor[0] / ratio_escala, point_visor[1] / ratio_escala)
            st.session_state["ultimo_click_mascara_real"] = point_real

            clicked_id = None
            if masks:
                clicked_id = _pick_mask_id_from_point(masks, point_real, base_image.size)
                if clicked_id and clicked_id != st.session_state.get("mascara_seleccionada_id"):
                    st.session_state["mascara_seleccionada_id"] = clicked_id
                    st.session_state["prompts_positivos"] = []
                    st.session_state["prompts_negativos"] = []

            selected_mask_click = _get_selected_mask()
            if selected_mask_click:
                if st.session_state["tipo_prompt_mascara"] == "Positivo":
                    st.session_state["prompts_positivos"].append(point_real)
                    selected_mask_click["estado_parte"] = "Positiva"
                    selected_mask_click["prompts_pos_count"] = int(
                        selected_mask_click.get("prompts_pos_count", 0)
                    ) + 1
                else:
                    st.session_state["prompts_negativos"].append(point_real)
                    selected_mask_click["estado_parte"] = "Negativa"
                    selected_mask_click["prompts_neg_count"] = int(
                        selected_mask_click.get("prompts_neg_count", 0)
                    ) + 1
                st.session_state["historial_estado_partes"].append(
                    {
                        "mascara_id": selected_mask_click.get("id"),
                        "tipo": st.session_state["tipo_prompt_mascara"],
                        "parte_tipo": selected_mask_click.get("parte_tipo", "Sin asignar"),
                        "x": round(float(point_real[0]), 1),
                        "y": round(float(point_real[1]), 1),
                        "estado_parte": selected_mask_click.get("estado_parte", "Sin revisar"),
                    }
                )
                st.session_state["mask_widget_key"] += 1
                st.rerun()

    with contenedor_lista_medidas:
        max_mascaras = st.slider("Número de máscaras candidatas", 3, 12, 8, key="max_mascaras_ui")
        if st.button("Mostrar máscaras posibles", type="primary"):
            with st.spinner("Generando máscaras candidatas..."):
                result = segmentar_mascaras_posibles(
                    image_file,
                    st.session_state["img_regla_bytes"],
                    max_mascaras=max_mascaras,
                )
            if result.get("error"):
                error_msg = str(result["error"])
                if "Modelo SAM inicializ" in error_msg:
                    st.warning(error_msg)
                else:
                    st.error(error_msg)
            else:
                masks = result.get("mascaras", [])
                st.session_state["mascaras_candidatas"] = _prepare_mask_items(masks)
                st.session_state["mascara_seleccionada_id"] = masks[0]["id"] if masks else None
                st.session_state["prompts_positivos"] = []
                st.session_state["prompts_negativos"] = []
                st.session_state["ultimo_click_mascara"] = None
                st.session_state["ultimo_click_mascara_real"] = None
                st.session_state["mask_widget_key"] += 1
                st.success(f"Se generaron {len(masks)} máscaras candidatas.")
                st.rerun()

        if not masks:
            st.caption("Aún no hay máscaras candidatas. Pulsa 'Mostrar máscaras posibles'.")
            return

        st.caption("Acción al hacer clic en la imagen: **Seleccionar + prompts (todo en uno)**")

        options = [mask["id"] for mask in masks]
        labels_by_id = {
            mask["id"]: (
                f"{mask['etiqueta']} · score {mask['score']:.3f} · área {mask['area_px']} px"
                f" · parte {mask.get('parte_tipo', 'Sin asignar')}"
                f" · estado {mask.get('estado_parte', 'Sin revisar')}"
            )
            for mask in masks
        }
        current_selected = st.session_state.get("mascara_seleccionada_id")
        if current_selected not in options:
            current_selected = options[0]
            st.session_state["mascara_seleccionada_id"] = current_selected

        selected_id = st.selectbox(
            "Lista de máscaras etiquetadas",
            options=options,
            index=options.index(current_selected),
            format_func=lambda mask_id: labels_by_id[mask_id],
        )
        if selected_id != st.session_state["mascara_seleccionada_id"]:
            st.session_state["mascara_seleccionada_id"] = selected_id
            st.session_state["prompts_positivos"] = []
            st.session_state["prompts_negativos"] = []
            st.session_state["ultimo_click_mascara"] = None
            st.session_state["ultimo_click_mascara_real"] = None
            st.session_state["mask_widget_key"] += 1
            st.rerun()

        selected_mask = _get_selected_mask()
        if not selected_mask:
            st.error("No se ha encontrado la máscara seleccionada.")
            return

        etiqueta_actual = selected_mask.get("etiqueta", "Máscara")
        nueva_etiqueta = st.text_input("Etiqueta de la máscara seleccionada", value=etiqueta_actual)
        if nueva_etiqueta != etiqueta_actual:
            selected_mask["etiqueta"] = nueva_etiqueta

        tipos_parte = [
            "Sin asignar",
            "Cefalón",
            "Tórax",
            "Pigidio",
            "Axial",
            "Pleural izquierda",
            "Pleural derecha",
            "Resto",
        ]
        tipo_actual = str(selected_mask.get("parte_tipo", "Sin asignar"))
        if tipo_actual not in tipos_parte:
            tipo_actual = "Sin asignar"
        tipo_elegido = st.selectbox(
            "Parte anatómica",
            options=tipos_parte,
            index=tipos_parte.index(tipo_actual),
        )
        if tipo_elegido != selected_mask.get("parte_tipo"):
            selected_mask["parte_tipo"] = tipo_elegido

        estado_actual = str(selected_mask.get("estado_parte", "Sin revisar"))
        st.caption(f"Estado de la parte seleccionada: **{estado_actual}**")
        col_estado_a, col_estado_b, col_estado_c = st.columns(3)
        with col_estado_a:
            if st.button("Marcar parte +", use_container_width=True):
                selected_mask["estado_parte"] = "Positiva"
                st.session_state["historial_estado_partes"].append(
                    {
                        "mascara_id": selected_mask.get("id"),
                        "tipo": "MarcaParte",
                        "parte_tipo": selected_mask.get("parte_tipo", "Sin asignar"),
                        "x": None,
                        "y": None,
                        "estado_parte": "Positiva",
                    }
                )
                st.rerun()
        with col_estado_b:
            if st.button("Marcar parte -", use_container_width=True):
                selected_mask["estado_parte"] = "Negativa"
                st.session_state["historial_estado_partes"].append(
                    {
                        "mascara_id": selected_mask.get("id"),
                        "tipo": "MarcaParte",
                        "parte_tipo": selected_mask.get("parte_tipo", "Sin asignar"),
                        "x": None,
                        "y": None,
                        "estado_parte": "Negativa",
                    }
                )
                st.rerun()
        with col_estado_c:
            if st.button("Quitar marca", use_container_width=True):
                selected_mask["estado_parte"] = "Sin revisar"
                st.session_state["historial_estado_partes"].append(
                    {
                        "mascara_id": selected_mask.get("id"),
                        "tipo": "MarcaParte",
                        "parte_tipo": selected_mask.get("parte_tipo", "Sin asignar"),
                        "x": None,
                        "y": None,
                        "estado_parte": "Sin revisar",
                    }
                )
                st.rerun()

        st.radio(
            "Tipo de prompt al hacer clic",
            ["Positivo", "Negativo"],
            horizontal=True,
            key="tipo_prompt_mascara",
        )
        st.caption(
            f"Prompts: +{len(st.session_state['prompts_positivos'])} / "
            f"-{len(st.session_state['prompts_negativos'])}"
        )
        ultimo_click = st.session_state.get("ultimo_click_mascara_real")
        if ultimo_click:
            st.caption(f"Último clic guardado: x={ultimo_click[0]:.1f}, y={ultimo_click[1]:.1f}")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if st.button("Deshacer +", use_container_width=True):
                if st.session_state["prompts_positivos"]:
                    st.session_state["prompts_positivos"].pop()
                    st.session_state["mask_widget_key"] += 1
                    st.rerun()
        with col_b:
            if st.button("Deshacer -", use_container_width=True):
                if st.session_state["prompts_negativos"]:
                    st.session_state["prompts_negativos"].pop()
                    st.session_state["mask_widget_key"] += 1
                    st.rerun()
        with col_c:
            if st.button("Limpiar prompts", use_container_width=True):
                st.session_state["prompts_positivos"] = []
                st.session_state["prompts_negativos"] = []
                st.session_state["mask_widget_key"] += 1
                st.rerun()

        if st.button("Rehacer máscara con prompts", type="primary"):
            if not st.session_state["prompts_positivos"] and not st.session_state["prompts_negativos"]:
                st.warning("Añade al menos un prompt positivo o negativo.")
            else:
                with st.spinner("Refinando máscara seleccionada..."):
                    result = refinar_mascara(
                        image_file=image_file,
                        img_bytes=st.session_state["img_regla_bytes"],
                        mascara=selected_mask,
                        prompts_positivos=st.session_state["prompts_positivos"],
                        prompts_negativos=st.session_state["prompts_negativos"],
                    )

                if result.get("error"):
                    st.error(result["error"])
                else:
                    _replace_selected_mask(result["mascara"])
                    st.session_state["prompts_positivos"] = []
                    st.session_state["prompts_negativos"] = []
                    st.session_state["ultimo_click_mascara"] = None
                    st.session_state["ultimo_click_mascara_real"] = None
                    st.session_state["mask_widget_key"] += 1
                    st.success("Máscara refinada correctamente.")
                    st.rerun()

        st.dataframe(
            [
                {
                    "ID": mask["id"],
                    "Etiqueta": mask["etiqueta"],
                    "Score": round(mask["score"], 3),
                    "Área (px)": mask["area_px"],
                    "Origen": mask.get("source", ""),
                    "Parte": mask.get("parte_tipo", "Sin asignar"),
                    "Estado parte": mask.get("estado_parte", "Sin revisar"),
                    "Prompts +": int(mask.get("prompts_pos_count", 0)),
                    "Prompts -": int(mask.get("prompts_neg_count", 0)),
                }
                for mask in masks
            ],
            hide_index=True,
            width="stretch",
        )

        historial = st.session_state.get("historial_estado_partes", [])
        if historial:
            st.caption("Historial de validación (parte positiva/negativa y prompts)")
            historial_view = []
            for item in historial[-50:]:
                row = dict(item)
                if row.get("x") == "":
                    row["x"] = None
                if row.get("y") == "":
                    row["y"] = None
                historial_view.append(row)
            st.dataframe(historial_view, hide_index=True, width="stretch")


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
    contenedor_controles_modo = st.container()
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
        _reset_mask_mode_state()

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
                    st.session_state["img_final"] = result["img"]
                    st.session_state["step"] = 2
                    contenedor_info.success("Trilobite segmentado con éxito.")
                    contenedor_imagen.image(
                        st.session_state["img_final"],
                        caption="Paso 2: Trilobite Segmentado",
                        width="stretch",
                    )

if st.session_state["step"] == 2 and st.session_state["img_final"]:
    with contenedor_controles_modo:
        st.radio(
            "Modo interactivo",
            ["Medición", "Máscaras"],
            horizontal=True,
            key="modo_interactivo",
        )

    if st.session_state["modo_interactivo"] == "Medición":
        _render_medicion_mode(contenedor_imagen, contenedor_info, contenedor_lista_medidas)
    else:
        _render_mask_mode(image_file, contenedor_imagen, contenedor_info, contenedor_lista_medidas)
