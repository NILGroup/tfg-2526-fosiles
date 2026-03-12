from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


def _draw_measurements(
    img_visor: Image.Image,
    mediciones: List[dict],
    ratio_escala: float,
) -> Image.Image:
    """Dibuja las mediciones guardadas en el estado sobre la imagen del visor."""
    overlay = Image.new("RGBA", img_visor.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default(size=20)

    for m in mediciones:
        p1 = (m["p1"][0] * ratio_escala, m["p1"][1] * ratio_escala)
        p2 = (m["p2"][0] * ratio_escala, m["p2"][1] * ratio_escala)
        draw.line([p1, p2], fill="#00FFFF", width=3)

        r = 4
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill="#00FFFF")
        draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill="#00FFFF")

        bbox = draw.textbbox((p1[0], p1[1] - 20), f"{m['label']}", font=font, anchor="ms")
        padding = 4
        rect_bbox = (bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding)
        draw.rectangle(rect_bbox, fill=(0, 0, 0, 180))
        draw.text(
            (p1[0], p1[1] - 20),
            f"{m['label']}",
            fill="white",
            font=font,
            anchor="ms",
            align="center",
        )

    return Image.alpha_composite(img_visor, overlay)


def _draw_scale_1mm(
    img_rgb: Image.Image,
    ratio_px_mm: Optional[float],
    ratio_escala: float,
) -> None:
    """Dibuja una escala de 1 mm entre dos líneas verticales."""
    if not ratio_px_mm or ratio_px_mm <= 0:
        return

    px_1mm = max(int(round(ratio_px_mm * ratio_escala)), 1)
    draw = ImageDraw.Draw(img_rgb)
    font = ImageFont.load_default(size=16)

    margin = 24
    x1 = margin
    x2 = x1 + px_1mm
    max_x = img_rgb.width - margin
    if x2 > max_x:
        x1 = max_x - px_1mm
        x2 = max_x
    if x1 < margin:
        # Si no cabe una escala real de 1 mm en el visor, no se dibuja.
        return

    y_bottom = img_rgb.height - margin
    y_top = max(margin, y_bottom - 48)

    # Dibujo con borde negro para contraste y trazo blanco visible.
    draw.line([(x1, y_top), (x1, y_bottom)], fill="black", width=5)
    draw.line([(x2, y_top), (x2, y_bottom)], fill="black", width=5)
    draw.line([(x1, y_top), (x1, y_bottom)], fill="white", width=3)
    draw.line([(x2, y_top), (x2, y_bottom)], fill="white", width=3)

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
    """Dibuja la escala exactamente entre dos marcas detectadas de la regla."""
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

    if orientation == "horizontal" and "x" in mark_1 and "x" in mark_2 and y_min is not None and y_max is not None:
        x1 = int(round(mark_1["x"] * ratio_escala))
        x2 = int(round(mark_2["x"] * ratio_escala))
        y1 = int(round(y_min * ratio_escala))
        y2 = int(round(y_max * ratio_escala))
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1 = max(0, min(img_rgb.width - 1, x1))
        x2 = max(0, min(img_rgb.width - 1, x2))
        y1 = max(0, min(img_rgb.height - 1, y1))
        y2 = max(0, min(img_rgb.height - 1, y2))

        draw.line([(x1, y1), (x1, y2)], fill="black", width=5)
        draw.line([(x2, y1), (x2, y2)], fill="black", width=5)
        draw.line([(x1, y1), (x1, y2)], fill="white", width=3)
        draw.line([(x2, y1), (x2, y2)], fill="white", width=3)

        text_x = (x1 + x2) / 2
        text_y = max(12, y1 - 8)
    elif orientation == "vertical" and "y" in mark_1 and "y" in mark_2 and x_min is not None and x_max is not None:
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

    label = "1 mm"
    bbox = draw.textbbox((text_x, text_y), label, font=font, anchor="ms")
    pad = 3
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill="black")
    draw.text((text_x, text_y), label, fill="white", font=font, anchor="ms")
    return True


def _draw_temp_clicks(img_rgb: Image.Image, clicks_temp: List[Tuple[int, int]]) -> None:
    """Dibuja los clicks temporales sobre la imagen del visor."""
    draw_temp = ImageDraw.Draw(img_rgb)

    for pt in clicks_temp:
        r = 5
        draw_temp.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r], fill="red", outline="white")

    if len(clicks_temp) == 2:
        draw_temp.line([clicks_temp[0], clicks_temp[1]], fill="red", width=2)


def build_viewer_image(
    original: Image.Image,
    mediciones: List[dict],
    clicks_temp: List[Tuple[int, int]],
    ancho_visor: int,
    ratio_px_mm: Optional[float] = None,
    escala_ref: Optional[Dict[str, Any]] = None,
) -> Tuple[Image.Image, float, int]:
    """Construye la imagen del visor con mediciones, escala de 1 mm y clicks temporales."""
    w_original, h_original = original.size
    ratio_escala = ancho_visor / w_original
    alto_visor = int(h_original * ratio_escala)

    img_visor = original.resize((ancho_visor, alto_visor)).convert("RGBA")
    img_visor = _draw_measurements(img_visor, mediciones, ratio_escala).convert("RGB")
    if not _draw_scale_from_marks(img_visor, escala_ref, ratio_escala):
        _draw_scale_1mm(img_visor, ratio_px_mm, ratio_escala)
    _draw_temp_clicks(img_visor, clicks_temp)

    return img_visor, ratio_escala, alto_visor
