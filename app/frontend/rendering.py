"""Funciones de renderizado para el visor: dibuja mediciones, prompts y escalas
sobre imágenes para su visualización interactiva en Streamlit."""

from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

MARGIN_ESCALA_REF = 24

# ----------------------------
# ---- FUNCIONES PRIVADAS ----
# ----------------------------

def _draw_measurements(
    img_visor: Image.Image,
    mediciones: List[dict],
    ratio_escala: float,
) -> Image.Image:
    """Dibuja las mediciones guardadas en el estado sobre la imagen del visor, escalando las coordenadas"""
    # Se crea una capa transparente para dibujar las mediciones
    overlay = Image.new("RGBA", img_visor.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default(size=20) # Fuente del texto

    # Dibujar mediciones guardadas en el estado
    for m in mediciones:
        # Conversión: real -> visor
        p1 = (m["p1"][0] * ratio_escala, m["p1"][1] * ratio_escala)
        p2 = (m["p2"][0] * ratio_escala, m["p2"][1] * ratio_escala)
        # Línea
        draw.line([p1, p2], fill="#00FFFF", width=3)
        # Puntos
        r = 4
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill="#00FFFF")
        draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill="#00FFFF")
        
        # Rectángulo de fondo para el texto
        bbox = draw.textbbox((p1[0], p1[1] - 20), f"{m['label']}", font=font, anchor="ms")
        padding = 4
        rect_bbox = (bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding)
        draw.rectangle(rect_bbox, fill=(0, 0, 0, 180))
        
        # Texto con el valor de la medición
        draw.text(
            (p1[0], p1[1] - 20),
            f"{m['label']}",
            fill="white",
            font=font,
            anchor="ms",
            align="center",
        )

    # Se devuelve la imagen del visor con la capa de mediciones superpuesta
    return Image.alpha_composite(img_visor, overlay)

def _draw_temp_clicks(img_rgb: Image.Image, clicks_temp: List[Tuple[int, int]]) -> None:
    """Dibuja los clicks temporales sobre la imagen del visor. Si hay dos clicks, también 
    dibuja una línea entre ellos."""
    draw_temp = ImageDraw.Draw(img_rgb)

    # Puntos de los clicks temporales
    for pt in clicks_temp:
        r = 5
        draw_temp.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r], fill="red", outline="white")

    # Línea entre dos clics
    if len(clicks_temp) == 2:
        draw_temp.line([clicks_temp[0], clicks_temp[1]], fill="red", width=2)

def _draw_scale_generic(
    img_rgb: Image.Image,
    ratio_px_mm: Optional[float],
    ratio_escala: float,
) -> None:
    """
    Dibuja una escala genérica de 1 mm en la esquina inferior izquierda de la imagen.
    Se utiliza como alternativa cuando no se dispone de la ubicación exacta de las marcas
    de la regla, pero sí se conoce el ratio píxel/milímetro.

    Args:
        img_rgb: Imagen PIL donde se dibujará la escala.
        ratio_px_mm: Relación de píxeles por milímetro de la imagen original.
        ratio_escala: Factor de escalado entre la imagen original y la del visor.
    """
    if not ratio_px_mm or ratio_px_mm <= 0:
        return

    # Calcular cuántos píxeles en el visor representan 1 mm real
    px_1mm = max(int(round(ratio_px_mm * ratio_escala)), 1)
    draw = ImageDraw.Draw(img_rgb)
    font = ImageFont.load_default(size=16)

    # Configuración de márgenes y posición (esquina inferior izquierda por defecto)
    x1 = MARGIN_ESCALA_REF
    x2 = x1 + px_1mm
    max_x = img_rgb.width - MARGIN_ESCALA_REF
    if x2 > max_x:
        x1 = max_x - px_1mm
        x2 = max_x
    if x1 < MARGIN_ESCALA_REF:
        return

    y_bottom = img_rgb.height - MARGIN_ESCALA_REF
    y_top = max(MARGIN_ESCALA_REF, y_bottom - 48)

    # Líneas de referencia blancas con borde negro
    draw.line([(x1, y_top), (x1, y_bottom)], fill="black", width=5)
    draw.line([(x2, y_top), (x2, y_bottom)], fill="black", width=5)
    draw.line([(x1, y_top), (x1, y_bottom)], fill="white", width=3)
    draw.line([(x2, y_top), (x2, y_bottom)], fill="white", width=3)

    # Etiqueta de texto "1 mm" con fondo negro para legibilidad
    label = "1 mm"
    text_x = (x1 + x2) / 2
    text_y = y_top - 10
    bbox = draw.textbbox((text_x, text_y), label, font=font, anchor="ms")
    pad = 3
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill="black")
    draw.text((text_x, text_y), label, fill="white", font=font, anchor="ms")

def _draw_scale_from_marks(
    img_rgb: Image.Image,
    escala_ref: Optional[Dict[str, Any]],
    ratio_escala: float,
) -> bool:
    """
    Dibuja la escala visual situándola exactamente sobre las marcas detectadas en la regla.
    A diferencia de _draw_scale_1mm, esta función usa las coordenadas reales de las 
    marcas de 1mm identificadas por el AnalizadorRegla.

    Args:
        img_rgb: Imagen PIL donde se dibujará.
        escala_ref: Diccionario con la orientación y coordenadas (mark_1, mark_2, bbox) 
                    enviado por el backend.
        ratio_escala: Factor de escalado del visor.

    Returns:
        bool: True si pudo dibujar la escala con éxito, False en caso contrario.
    """
    if not escala_ref:
        return False

    orientation = escala_ref.get("orientation")
    mark_1 = escala_ref.get("mark_1", {})
    mark_2 = escala_ref.get("mark_2", {})
    y_min = escala_ref.get("y_min")
    y_max = escala_ref.get("y_max")
    x_min = escala_ref.get("x_min")
    x_max = escala_ref.get("x_max")
    
    if orientation not in {"horizontal", "vertical"}:
        return False

    draw = ImageDraw.Draw(img_rgb)
    font = ImageFont.load_default(size=16)

    # Caso Regla Horizontal: Dibuja dos líneas verticales que delimitan 1mm
    if orientation == "horizontal" \
    and "x" in mark_1 and "x" in mark_2 and y_min is not None and y_max is not None:
        x1 = int(round(mark_1["x"] * ratio_escala))
        x2 = int(round(mark_2["x"] * ratio_escala))
        y1 = int(round(y_min * ratio_escala))
        y2 = int(round(y_max * ratio_escala))
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        
        # Limitar coordenadas al tamaño de la imagen del visor
        x1 = max(0, min(img_rgb.width - 1, x1))
        x2 = max(0, min(img_rgb.width - 1, x2))
        y1 = max(0, min(img_rgb.height - 1, y1))
        y2 = max(0, min(img_rgb.height - 1, y2))

        # Líneas de referencia blancas con borde negro
        draw.line([(x1, y1), (x1, y2)], fill="black", width=5)
        draw.line([(x2, y1), (x2, y2)], fill="black", width=5)
        draw.line([(x1, y1), (x1, y2)], fill="white", width=3)
        draw.line([(x2, y1), (x2, y2)], fill="white", width=3)

        text_x = (x1 + x2) / 2
        # Arriba si cabe, abajo si no
        if y1 - 24 >= 12:
            text_y = y1 - 12
        else:
            text_y = y2 + 16

    # Caso Regla Vertical: Dibuja dos líneas horizontales que delimitan 1mm
    elif orientation == "vertical" \
    and "y" in mark_1 and "y" in mark_2 and x_min is not None and x_max is not None:
        y1 = int(round(mark_1["y"] * ratio_escala))
        y2 = int(round(mark_2["y"] * ratio_escala))
        x1 = int(round(x_min * ratio_escala))
        x2 = int(round(x_max * ratio_escala))
        y1, y2 = sorted((y1, y2))
        x1, x2 = sorted((x1, x2))

        x1 = max(0, min(img_rgb.width - 1, x1))
        x2 = max(0, min(img_rgb.width - 1, x2))
        y1 = max(0, min(img_rgb.height - 1, y1))
        y2 = max(0, min(img_rgb.height - 1, y2))

        draw.line([(x1, y1), (x2, y1)], fill="black", width=5)
        draw.line([(x1, y2), (x2, y2)], fill="black", width=5)
        draw.line([(x1, y1), (x2, y1)], fill="white", width=3)
        draw.line([(x1, y2), (x2, y2)], fill="white", width=3)

        text_y = (y1 + y2) / 2
        # Izquierda si cabe, derecha si no, centro como último recurso
        if x1 - 40 >= 0:
            text_x = x1 - 30
        elif x2 + 40 < img_rgb.width:
            text_x = x2 + 30
        else:
            text_x = (x1 + x2) / 2
    else:
        return False

    # Etiqueta de texto "1 mm" con fondo negro para legibilidad
    label = "1 mm"
    bbox = draw.textbbox((text_x, text_y), label, font=font, anchor="ms")
    pad = 3
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill="black")
    draw.text((text_x, text_y), label, fill="white", font=font, anchor="ms")

    return True

# ----------------------------
# ---- FUNCIONES PÚBLICAS ----
# ----------------------------

def draw_scale(
    img_rgb: Image.Image,
    ratio_px_mm: Optional[float],
    escala_ref: Optional[Dict[str, Any]],
    ratio_escala: float,
) -> None:
    """Dibuja la escala de referencia (1 mm) sobre la imagen del visor."""
    if not _draw_scale_from_marks(img_rgb, escala_ref, ratio_escala):
        _draw_scale_generic(img_rgb, ratio_px_mm, ratio_escala)

def draw_prompt_points(
    st,
    img_visor: Image.Image,
    ratio_escala: float,
) -> None:
    """Dibuja los puntos de los prompts positivos y negativos acumulados en el estado sobre la imagen del visor."""
    draw = ImageDraw.Draw(img_visor)
    for x_real, y_real in st.session_state.get("mask_prompts_positivos", []):
        x = x_real * ratio_escala
        y = y_real * ratio_escala
        r = 6
        draw.ellipse([x - r, y - r, x + r, y + r], fill="#00C853", outline="white", width=2)
    for x_real, y_real in st.session_state.get("mask_prompts_negativos", []):
        x = x_real * ratio_escala
        y = y_real * ratio_escala
        r = 6
        draw.ellipse([x - r, y - r, x + r, y + r], fill="#D50000", outline="white", width=2)
        draw.line([(x - 4, y - 4), (x + 4, y + 4)], fill="white", width=2)
        draw.line([(x - 4, y + 4), (x + 4, y - 4)], fill="white", width=2)

    # Dibujar caja en progreso (1 click hecho)
    box_clicks = st.session_state.get("mask_box_clicks", [])
    if len(box_clicks) == 1:
        x = box_clicks[0][0] * ratio_escala
        y = box_clicks[0][1] * ratio_escala
        r = 6
        draw.ellipse([x - r, y - r, x + r, y + r], fill="#FFA000", outline="white", width=2)
    elif len(box_clicks) == 2:
        x1 = box_clicks[0][0] * ratio_escala
        y1 = box_clicks[0][1] * ratio_escala
        x2 = box_clicks[1][0] * ratio_escala
        y2 = box_clicks[1][1] * ratio_escala
        draw.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], outline="#FFA000", width=3)

def draw_mask_measurements(
    img_visor: Image.Image,
    medidas: dict,
    ratio_escala: float,
) -> None:
    """Dibuja las líneas de medición (ancho/alto) sobre la imagen del visor en la zona
    más ancha y más alta de la máscara."""
    draw = ImageDraw.Draw(img_visor)
    font = ImageFont.load_default(size=18)

    # Línea de ancho (horizontal en la fila más ancha)
    la = medidas.get("linea_ancho", {})
    if la.get("p1") and la.get("p2"):
        p1 = (la["p1"][0] * ratio_escala, la["p1"][1] * ratio_escala)
        p2 = (la["p2"][0] * ratio_escala, la["p2"][1] * ratio_escala)
        # Línea
        draw.line([p1, p2], fill="#00FFFF", width=2)
        # Puntos
        r = 4
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill="#00FFFF")
        draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill="#00FFFF")

        # Etiqueta en un extremo para no tapar la línea
        label = f"{medidas['ancho_mm']:.2f} mm"
        x_extremo = min(p1[0], p2[0])
        y_base = p1[1]
        x_label = x_extremo - 75
        y_label = y_base - 12
        bbox_preview = draw.textbbox((x_label, y_label), label, font=font, anchor="ls")
        if bbox_preview[1] < 0:
            y_label = y_base + 16
        if bbox_preview[2] > img_visor.width:
            x_label = img_visor.width - 6
        bbox = draw.textbbox((x_label, y_label), label, font=font, anchor="ls")
        padding = 3
        draw.rectangle((bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding), fill=(0, 0, 0, 200))
        draw.text((x_label, y_label), label, fill="white", font=font, anchor="ls")

    # Línea de alto (vertical en la columna más alta)
    la2 = medidas.get("linea_alto", {})
    if la2.get("p1") and la2.get("p2"):
        p1 = (la2["p1"][0] * ratio_escala, la2["p1"][1] * ratio_escala)
        p2 = (la2["p2"][0] * ratio_escala, la2["p2"][1] * ratio_escala)
        draw.line([p1, p2], fill="#00FFFF", width=2)
        r = 4
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill="#00FFFF")
        draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill="#00FFFF")

        # Etiqueta en el extremo superior para no tapar la línea
        label = f"{medidas['alto_mm']:.2f} mm"
        y_extremo = min(p1[1], p2[1])
        x_base = p1[0]
        x_label = x_base + 16
        y_label = y_extremo - 8
        bbox_preview = draw.textbbox((x_label, y_label), label, font=font, anchor="ls")
        if bbox_preview[2] > img_visor.width:
            x_label = x_base - 16
        if bbox_preview[1] < 0:
            y_label = y_extremo + 16
        bbox = draw.textbbox((x_label, y_label), label, font=font, anchor="ls")
        pad = 3
        draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=(0, 0, 0, 200))
        draw.text((x_label, y_label), label, fill="white", font=font, anchor="ls")

def build_viewer_image(
    original: Image.Image,
    mediciones: List[dict],
    clicks_temp: List[Tuple[int, int]],
    ancho_visor: int,
    ratio_px_mm: Optional[float] = None,
    escala_ref: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, float, int]:
    """Construye la imagen que se mostrará en el visor, superponiendo las mediciones y clicks 
    temporales sobre la imagen original redimensionada."""
    w_original, h_original = original.size
    ratio_escala = ancho_visor / w_original
    alto_visor = int(h_original * ratio_escala)

    # Redimensionar la imagen original para que se ajuste al ancho del visor, manteniendo la relación de aspecto
    img_visor = original.resize((ancho_visor, alto_visor)).convert("RGBA")

    # Dibuja las mediciones guardadas en el estado
    img_visor = _draw_measurements(img_visor, mediciones, ratio_escala).convert("RGB")

    # Dibuja los clicks temporales sobre la imagen
    _draw_temp_clicks(img_visor, clicks_temp)
    
    # Si no se ha dibujado la escala de referencia, se dibuja
    if not _draw_scale_from_marks(img_visor, escala_ref, ratio_escala):
        _draw_scale_generic(img_visor, ratio_px_mm, ratio_escala)

    return img_visor, ratio_escala, alto_visor
