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


def decode_mask_base64(mask_base64: str) -> np.ndarray:
    """Decodifica una máscara binaria en base64 a array booleano."""
    try:
        raw = base64.b64decode(mask_base64)
    except Exception as exc:
        raise ValueError("No se pudo decodificar la máscara base64") from exc

    mask = decode_image(raw)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    return mask > 127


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


def encode_png_base64(img: np.ndarray) -> str:
    """Codifica una imagen en PNG y la convierte a base64."""
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")


def encode_mask_base64(mask: np.ndarray) -> str:
    """Codifica una máscara booleana/binaria como PNG en base64."""
    if mask.dtype != np.uint8:
        mask_u8 = (mask.astype(np.uint8)) * 255
    else:
        mask_u8 = mask
    return encode_png_base64(mask_u8)
