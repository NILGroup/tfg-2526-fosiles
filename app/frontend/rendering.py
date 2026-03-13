import base64
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MARGIN_ESCALA_REF = 24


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
        text_y = max(12, y1 - 8)
        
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

        text_x = x2 + 24
        text_y = (y1 + y2) / 2
    else:
        return False

    # Etiqueta de texto "1 mm" con fondo negro para legibilidad
    label = "1 mm"
    bbox = draw.textbbox((text_x, text_y), label, font=font, anchor="ms")
    pad = 3
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill="black")
    draw.text((text_x, text_y), label, fill="white", font=font, anchor="ms")

    return True

def _decode_mask_base64(mask_base64: Optional[str]) -> Optional[np.ndarray]:
    if not mask_base64:
        return None
    try:
        raw = base64.b64decode(mask_base64)
        mask = Image.open(BytesIO(raw)).convert("L")
        return np.array(mask) > 127
    except Exception:
        return None


def _draw_mask_overlay(
    img_rgba: Image.Image,
    mask_base64: Optional[str],
    color: Tuple[int, int, int, int] = (255, 180, 0, 110),
) -> Image.Image:
    mask_array = _decode_mask_base64(mask_base64)
    if mask_array is None:
        return img_rgba

    if mask_array.shape != (img_rgba.height, img_rgba.width):
        mask_img = Image.fromarray((mask_array.astype(np.uint8)) * 255).resize(
            (img_rgba.width, img_rgba.height), resample=Image.Resampling.NEAREST
        )
        mask_array = np.array(mask_img) > 127

    overlay = np.zeros((img_rgba.height, img_rgba.width, 4), dtype=np.uint8)
    overlay[mask_array] = color
    return Image.alpha_composite(img_rgba, Image.fromarray(overlay, mode="RGBA"))


def _draw_prompt_points(
    img_rgb: Image.Image,
    positivos: List[Tuple[float, float]],
    negativos: List[Tuple[float, float]],
    ratio_escala: float,
) -> None:
    draw = ImageDraw.Draw(img_rgb)

    for x_real, y_real in positivos:
        x = x_real * ratio_escala
        y = y_real * ratio_escala
        r = 6
        draw.ellipse([x - r, y - r, x + r, y + r], fill="#00C853", outline="white", width=2)

    for x_real, y_real in negativos:
        x = x_real * ratio_escala
        y = y_real * ratio_escala
        r = 6
        draw.ellipse([x - r, y - r, x + r, y + r], fill="#D50000", outline="white", width=2)
        draw.line([(x - 4, y - 4), (x + 4, y + 4)], fill="white", width=2)
        draw.line([(x - 4, y + 4), (x + 4, y - 4)], fill="white", width=2)


def _draw_last_click_marker(
    img_rgb: Image.Image,
    ultimo_click_real: Optional[Tuple[float, float]],
    ratio_escala: float,
) -> None:
    """Dibuja un marcador visible del último clic en modo máscaras."""
    if not ultimo_click_real:
        return

    x = ultimo_click_real[0] * ratio_escala
    y = ultimo_click_real[1] * ratio_escala
    draw = ImageDraw.Draw(img_rgb)

    r_outer = 9
    r_inner = 4
    draw.ellipse(
        [x - r_outer, y - r_outer, x + r_outer, y + r_outer],
        outline="#FFD600",
        width=3,
    )
    draw.ellipse([x - r_inner, y - r_inner, x + r_inner, y + r_inner], fill="#FFD600")
    draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill="white")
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


def build_mask_viewer_image(
    original: Image.Image,
    mask_base64: Optional[str],
    prompts_positivos: List[Tuple[float, float]],
    prompts_negativos: List[Tuple[float, float]],
    ultimo_click_real: Optional[Tuple[float, float]],
    ancho_visor: int,
) -> Tuple[Image.Image, float, int]:
    """Construye la imagen del visor para el modo máscaras."""
    w_original, h_original = original.size
    ratio_escala = ancho_visor / w_original
    alto_visor = int(h_original * ratio_escala)

    img_visor = original.resize((ancho_visor, alto_visor)).convert("RGBA")
    img_visor = _draw_mask_overlay(img_visor, mask_base64).convert("RGB")
    _draw_prompt_points(img_visor, prompts_positivos, prompts_negativos, ratio_escala)
    _draw_last_click_marker(img_visor, ultimo_click_real, ratio_escala)

    return img_visor, ratio_escala, alto_visor


def build_mask_candidates_viewer_image(
    original: Image.Image,
    mascaras: List[Dict[str, Any]],
    selected_id: Optional[str],
    prompts_positivos: Optional[List[Tuple[float, float]]],
    prompts_negativos: Optional[List[Tuple[float, float]]],
    ultimo_click_real: Optional[Tuple[float, float]],
    ancho_visor: int,
) -> Tuple[Image.Image, float, int]:
    """
    Construye un visor con TODAS las máscaras candidatas coloreadas para
    que el usuario pueda seleccionar una haciendo clic (azul/verde/rojo...).
    """
    w_original, h_original = original.size
    ratio_escala = ancho_visor / w_original
    alto_visor = int(h_original * ratio_escala)

    img_visor = original.resize((ancho_visor, alto_visor)).convert("RGBA")
    overlay = np.zeros((alto_visor, ancho_visor, 4), dtype=np.uint8)
    palette = [
        (33, 150, 243),   # azul
        (76, 175, 80),    # verde
        (244, 67, 54),    # rojo
        (156, 39, 176),   # violeta
        (255, 152, 0),    # naranja
        (0, 188, 212),    # cian
        (139, 195, 74),   # lima
        (121, 85, 72),    # marrón
    ]

    for idx, mask in enumerate(mascaras):
        mask_array = _decode_mask_base64(mask.get("mascara"))
        if mask_array is None:
            continue
        if mask_array.shape != (alto_visor, ancho_visor):
            mask_img = Image.fromarray((mask_array.astype(np.uint8)) * 255).resize(
                (ancho_visor, alto_visor), resample=Image.Resampling.NEAREST
            )
            mask_array = np.array(mask_img) > 127

        r, g, b = palette[idx % len(palette)]
        alpha = 150 if str(mask.get("id")) == str(selected_id) else 95
        overlay[mask_array] = (r, g, b, alpha)

    img_visor = Image.alpha_composite(img_visor, Image.fromarray(overlay, mode="RGBA")).convert("RGB")
    _draw_prompt_points(
        img_visor,
        prompts_positivos or [],
        prompts_negativos or [],
        ratio_escala,
    )
    _draw_last_click_marker(img_visor, ultimo_click_real, ratio_escala)
    return img_visor, ratio_escala, alto_visor
