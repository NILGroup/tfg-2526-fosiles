import base64
from io import BytesIO
from typing import Dict, Optional

import requests
from PIL import Image

from .config import API_BASE_URL


def procesar_regla(image_file) -> Dict[str, Optional[object]]:
    files = {"file": (image_file.name, image_file.getvalue(), image_file.type)}
    response = requests.post(f"{API_BASE_URL}/procesar-regla/", files=files)

    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}"}

    data = response.json()
    if not data.get("success", True):
        return {"error": data.get("error", "Error al detectar la regla")}

    img_bytes = base64.b64decode(data["imagen_procesada"])
    img = Image.open(BytesIO(img_bytes))

    return {
        "ratio": data["ratio_px_mm"],
        "escala_ref": data.get("escala_ref"),
        "img_bytes": img_bytes,
        "img": img,
    }


def segmentar_trilobite(image_file, img_bytes: bytes) -> Dict[str, Optional[object]]:
    files = {"file": (image_file.name, img_bytes, image_file.type)}
    response = requests.post(f"{API_BASE_URL}/segmentar-trilobite/", files=files)

    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}"}

    data = response.json()
    if not data.get("success", True):
        return {"error": data.get("error", "Error en la segmentación")}

    img_bytes_final = base64.b64decode(data["imagen_procesada"])
    img = Image.open(BytesIO(img_bytes_final)).convert("RGB")

    return {
        "bbox": data["bbox"],
        "img_bytes": img_bytes_final,
        "img": img,
    }
