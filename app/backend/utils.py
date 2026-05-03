"""Utilidades auxiliares para el backend: decodificación/codificación de imágenes,
superposición de máscaras y parseo de prompts de puntos enviados en JSON."""

import base64
from typing import Tuple, List
import cv2
import numpy as np
import json

MASKS_COLOR = (28, 201, 188) # Color para superponer las máscaras (RGB)

def decode_image(contents: bytes) -> np.ndarray:
    """Decodifica una imagen a partir de un array de bytes utilizando OpenCV."""
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo decodificar la imagen")
    return img

def encode_jpg_base64(img: np.ndarray) -> str:
    """Codifica una imagen en formato JPG y luego la convierte a una cadena base64 para su transmisión."""
    _, buffer = cv2.imencode(".jpg", img)
    return base64.b64encode(buffer).decode("utf-8")

def encode_png_base64(img: np.ndarray) -> str:
    """Codifica una imagen en formato PNG y luego la convierte a una cadena base64 para su transmisión."""
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")

def decode_png_base64_mask(mask_b64: str) -> np.ndarray:
    """Decodifica una máscara PNG en base64 y la convierte a binaria (0/255)."""
    raw = base64.b64decode(mask_b64)
    nparr = np.frombuffer(raw, np.uint8)
    mask = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("No se pudo decodificar la máscara base")
    return ((mask > 0).astype(np.uint8)) * 255

def overlay_mask(
    img: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = MASKS_COLOR,
    alpha: float = 0.3,
) -> np.ndarray:
    """Superpone una máscara sobre la imagen original con un color y transparencia especificados."""
    mask_visual = img.copy()

    # Convertir color de RGB a BGR para uso con OpenCV
    color_bgr = (color[2], color[1], color[0]) 

    mask_visual[mask > 0] = color_bgr
    return cv2.addWeighted(img, 1 - alpha, mask_visual, alpha, 0)

def parse_points(raw: str) -> List[Tuple[float, float]]:
    """Parsea una cadena JSON que representa una lista de puntos (x, y) y 
    devuelve una lista de tuplas de coordenadas que representan los prompts (clics)
    positivos/negativos introducidos por el usuario."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Formato de prompts inválido: debe ser JSON") from exc

    if not isinstance(data, list):
        raise ValueError("Formato de prompts inválido: se esperaba una lista")

    points: List[Tuple[float, float]] = []
    for item in data:
        if isinstance(item, dict):
            if "x" not in item or "y" not in item:
                raise ValueError("Cada prompt debe contener x e y")
            x, y = float(item["x"]), float(item["y"])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            x, y = float(item[0]), float(item[1])
        else:
            raise ValueError("Cada prompt debe ser {'x':..., 'y':...} o [x, y]")
        points.append((x, y))
    return points
