from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont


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
    draw_temp = ImageDraw.Draw(img_rgb)
    """Dibuja los clicks temporales sobre la imagen del visor. Si hay dos clicks, también 
    dibuja una línea entre ellos."""
    # Puntos de los clicks temporales
    for pt in clicks_temp:
        r = 5
        draw_temp.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r], fill="red", outline="white")

    # Línea entre dos clics
    if len(clicks_temp) == 2:
        draw_temp.line([clicks_temp[0], clicks_temp[1]], fill="red", width=2)


def build_viewer_image(
    original: Image.Image,
    mediciones: List[dict],
    clicks_temp: List[Tuple[int, int]],
    ancho_visor: int,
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

    return img_visor, ratio_escala, alto_visor
