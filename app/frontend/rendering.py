"""Funciones de renderizado para el visor: dibuja mediciones, prompts y escalas
sobre imágenes para su visualización interactiva en Streamlit."""

from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

MARGIN_ESCALA_REF = 24

# Colores por defecto
MEASUREMENTS_COLOR = "#00FFFF"
ARROW_COLOR = "#CB5254"


def create_default_viewer_image(width: int, height: Optional[int] = None) -> Image.Image:
    """Crea un fondo por defecto para mostrar en el visor antes de cargar datos."""
    if height is None:
        height = int(width * 0.62)

    # Fondo suave con panel blanco central y texto de bienvenida
    img = Image.new("RGBA", (width, height), (240, 242, 246, 1))

    return img.convert("RGB")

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
        draw.line([p1, p2], fill=MEASUREMENTS_COLOR, width=3)
        # Puntos
        r = 4
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=MEASUREMENTS_COLOR)
        draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill=MEASUREMENTS_COLOR)
        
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

def _draw_double_arrow(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    orientation: str,
) -> None:
    """Dibuja una flecha de doble punta entre dos puntos p1 y p2 (dos marcas consecutivas de la regla)."""
    base_head_len = 12
    base_head_half = 8
    base_line_width = 8
    min_body_len = 6

    if orientation == "horizontal":
        span = abs(p2[0] - p1[0])
    else:
        span = abs(p2[1] - p1[1])

    # Mantiene el estilo por defecto y solo reescala cuando el espacio es muy pequeño.
    required_span = 2 * base_head_len + min_body_len
    if span < required_span:
        scale = max(span / required_span, 0.35)
        head_len = max(2, int(round(base_head_len * scale)))
        head_half = max(2, int(round(base_head_half * scale)))
        line_width = max(2, int(round(base_line_width * scale)))

        # Garantiza que quede al menos un pequeño cuerpo entre puntas.
        max_head_len = max((span - 2) // 2, 2)
        head_len = min(head_len, max_head_len)
    else:
        head_len = base_head_len
        head_half = base_head_half
        line_width = base_line_width

    if orientation == "horizontal":
        # Se dibujan 2 triángulos en los extremos apuntando a izquierda y derecha
        x1, y = p1
        x2, _ = p2
        # El cuerpo llega justo hasta el inicio de cada triángulo
        body_start = (x1 + head_len, y)
        body_end = (x2 - head_len, y)
        left_head = [(x1, y), (x1 + head_len, y - head_half), (x1 + head_len, y + head_half)]
        right_head = [(x2, y), (x2 - head_len, y - head_half), (x2 - head_len, y + head_half)]
    else: # vertical
        # Se dibujan 2 triángulos arriba y abajo
        x, y1 = p1
        _, y2 = p2
        # El cuerpo llega justo hasta el inicio de cada triángulo
        body_start = (x, y1 + head_len)
        body_end = (x, y2 - head_len)
        left_head = [(x, y1), (x - head_half, y1 + head_len), (x + head_half, y1 + head_len)]
        right_head = [(x, y2), (x - head_half, y2 - head_len), (x + head_half, y2 - head_len)]

    # Trazo del cuerpo de la flecha (sin superponerse a las puntas)
    draw.line([body_start, body_end], fill=ARROW_COLOR, width=line_width)

    for tri in (left_head, right_head):
        draw.polygon(tri, fill=ARROW_COLOR)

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

    # Caso Regla Horizontal: dibuja una flecha entre dos marcas consecutivas (1 mm)
    if orientation == "horizontal" \
    and "x" in mark_1 and "x" in mark_2 and y_min is not None and y_max is not None:
        # Conversión de coordenadas reales a coordenadas del visor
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

        # Se dibuja la flecha de doble punta entre las dos marcas
        y_arrow = int(round((y1 + y2) / 2))
        _draw_double_arrow(draw, (x1, y_arrow), (x2, y_arrow), "horizontal")

        text_x = (x1 + x2) / 2
        # Arriba si cabe, abajo si no, pero cerca de la flecha
        if y_arrow - 18 >= 14: # 18 es la altura del texto + margen, 14 es el margen mínimo desde el borde
            text_y = y_arrow - 14
        else:
            text_y = y_arrow + 14

    # Caso Regla Vertical: dibuja una flecha entre dos marcas consecutivas (1 mm)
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

        x_arrow = int(round((x1 + x2) / 2))
        _draw_double_arrow(draw, (x_arrow, y1), (x_arrow, y2), "vertical")

        text_y = (y1 + y2) / 2
        # Izquierda si cabe, derecha si no, manteniendo la etiqueta cerca de la flecha
        if x_arrow - 50 >= 0:
            text_x = x_arrow - 34
        elif x_arrow + 50 < img_rgb.width:
            text_x = x_arrow + 34
        else:
            text_x = x_arrow
    else:
        return False

    # Etiqueta de texto "1 mm" con fondo negro para legibilidad
    label = "1 mm"
    bbox = draw.textbbox((text_x, text_y), label, font=font, anchor="ms")
    pad = 3
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill="black")
    draw.text((text_x, text_y), label, fill="white", font=font, anchor="ms")

    return True

def _draw_scalebar(
    img: Image.Image,
    ratio_px_mm: float,
    ratio_escala: float,
    margin: int = 18,
    bar_height: int = 10,
) -> None:
    """Dibuja una barra de escala cartográfica (segmentos alternos negro/blanco)
    en la esquina inferior derecha de la imagen."""
    w, h = img.size
    px_per_mm = ratio_px_mm * ratio_escala

    # Mayor valor "bonito" cuya barra quepa en el 40% del ancho del visor
    max_bar_px = int(w * 0.40)
    scale_mm = 0.5
    for nice in [5, 2, 1, 0.5]:
        if int(round(nice * px_per_mm)) <= max_bar_px:
            scale_mm = nice
            break

    bar_px = int(round(scale_mm * px_per_mm))
    if bar_px < 12:
        return

    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=14)
    tick_h = 4
    font_h  = 16  # altura aproximada del texto a tamaño 14

    # Anclar etiqueta total al borde derecho
    total_label = f"{int(scale_mm)} mm"
    label_w = int(draw.textlength(total_label, font=font))
    x1 = w - margin - label_w - 4       # Borde derecho separándose con el margen
    x0 = x1 - bar_px

    # Anclar barra al borde inferior
    ty = h - margin - 4                  # Base del texto separándose con el margen
    y1 = ty - font_h - tick_h - 2
    y0 = y1 - bar_height

    # Fondo oscuro en forma de caja, con padding y separado de los bordes
    padx = 10
    pady = 10
    box_fondo = [x0 - padx, y0 - tick_h - pady, x1 + label_w + padx, ty + pady]
    draw.rectangle(box_fondo, fill=(30, 30, 30))

    # Hacer que cada segmento mida 1 mm (o 2 si la escala es submilimétrica)
    n_segs = int(scale_mm) if scale_mm >= 1 else 2
    for i in range(n_segs):
        sx0 = int(round(x0 + i * bar_px / n_segs))
        sx1 = int(round(x0 + (i + 1) * bar_px / n_segs))
        draw.rectangle([sx0, y0, sx1, y1], fill="black" if i % 2 == 0 else "white")

    # Borde exterior blanco
    draw.rectangle([x0, y0, x1, y1], outline="white", width=1)

    # Ticks y etiquetas en 0, 1mm, 5mm y total
    milestones = [m for m in [0, 1, 5, scale_mm] if m <= scale_mm]
    for m in milestones:
        tx = int(round(x0 + m * px_per_mm))
        draw.line([(tx, y0 - tick_h), (tx, y0)], fill="white", width=1)
        draw.line([(tx, y1), (tx, y1 + tick_h)], fill="white", width=1)
        if m == scale_mm:
            draw.text((tx + label_w // 2, ty), total_label, fill="white", font=font, anchor="mb")
        else:
            draw.text((tx, ty), str(int(m)), fill="white", font=font, anchor="mb")


# ----------------------------
# ---- FUNCIONES PÚBLICAS ----
# ----------------------------

def draw_scalebar(
    img: Image.Image,
    ratio_px_mm: Optional[float],
    ratio_escala: float,
) -> None:
    """Dibuja la barra de escala cartográfica si hay ratio disponible."""
    if ratio_px_mm:
        _draw_scalebar(img, ratio_px_mm, ratio_escala)

def draw_scale(
    img_rgb: Image.Image,
    ratio_px_mm: Optional[float],
    escala_ref: Optional[Dict[str, Any]],
    ratio_escala: float,
) -> None:
    """Dibuja la escala de referencia (1 mm) sobre la imagen del visor."""
    _draw_scale_from_marks(img_rgb, escala_ref, ratio_escala)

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
    
    # Indicador sobre las marcas detectadas de la regla
    _draw_scale_from_marks(img_visor, escala_ref, ratio_escala)

    # Barra de escala cartográfica en esquina inferior derecha
    if ratio_px_mm:
        _draw_scalebar(img_visor, ratio_px_mm, ratio_escala)

    return img_visor, ratio_escala, alto_visor
