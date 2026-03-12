import base64
from typing import Tuple

import cv2
import numpy as np


def decode_image(contents: bytes) -> np.ndarray:
    """Decodifica una imagen a partir de un array de bytes utilizando OpenCV."""
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo decodificar la imagen")
    return img


def overlay_mask(
    img: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (255, 204, 0),
    alpha: float = 0.3,
) -> np.ndarray:
    """Superpone una máscara sobre la imagen original con un color y transparencia especificados."""
    mask_visual = img.copy()
    mask_visual[mask > 0] = color
    return cv2.addWeighted(img, 1 - alpha, mask_visual, alpha, 0)


def encode_jpg_base64(img: np.ndarray) -> str:
    """Codifica una imagen en formato JPG y luego la convierte a una cadena base64 para su transmisión."""
    _, buffer = cv2.imencode(".jpg", img)
    return base64.b64encode(buffer).decode("utf-8")
