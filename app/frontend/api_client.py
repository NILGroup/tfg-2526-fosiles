"""Cliente HTTP del frontend: envía imágenes y prompts al backend y transforma
las respuestas en objetos listos para mostrar en la interfaz."""

import base64
import json
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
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
        "escala_ref": data["escala_ref"],
        "img_bytes": img_bytes,
        "img": img,
    }

def segmentar_trilobite(image_file, img_bytes: bytes, px_mm: float) -> Dict[str, Optional[object]]:
    files = {"file": (image_file.name, img_bytes, image_file.type)}
    response = requests.post(f"{API_BASE_URL}/segmentar-trilobite/", files=files, data={"px_mm": str(px_mm)} )

    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}"}

    data = response.json()
    if not data.get("success", True):
        return {"error": data.get("error", "Error en la segmentación")}

    img_bytes_final = base64.b64decode(data["imagen_procesada"])
    mask_bytes = base64.b64decode(data["mascara"])
    img = Image.open(BytesIO(img_bytes_final)).convert("RGB")

    return {
        "bbox": data["bbox"],
        "img_bytes": img_bytes_final,
        "mask_bytes": mask_bytes,
        "img": img,
    }

def segmentar_punto(
    image_file,
    img_bytes: bytes,
    x: float,
    y: float,
    point_label: int = 1,
) -> Dict[str, Optional[object]]:
    files = {"file": (image_file.name, img_bytes, image_file.type)}
    data_payload = {"x": str(x), "y": str(y), "point_label": str(int(point_label))}
    response = requests.post(f"{API_BASE_URL}/segmentar-punto/", files=files, data=data_payload)

    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}"}

    data = response.json()
    if not data.get("success", True):
        return {"error": data.get("error", "Error en la segmentación por punto")}

    img_bytes_final = base64.b64decode(data["imagen_procesada"])
    img = Image.open(BytesIO(img_bytes_final)).convert("RGB")

    return {
        "img_bytes": img_bytes_final,
        "img": img,
    }

def segmentar_con_prompts(
    image_file,
    img_bytes: bytes,
    prompts_positivos: List[Tuple[float, float]],
    prompts_negativos: List[Tuple[float, float]],
    mask_base_bytes: Optional[bytes] = None,
    mask_ref_bytes: Optional[bytes] = None,
    box: Optional[List[float]] = None,
    px_mm: Optional[float] = None,
) -> Dict[str, Optional[object]]:
    files = {"file": (image_file.name, img_bytes, image_file.type)}
    data_payload = {
        "prompts_positivos": json.dumps(
            [{"x": float(p[0]), "y": float(p[1])} for p in prompts_positivos]
        ),
        "prompts_negativos": json.dumps(
            [{"x": float(p[0]), "y": float(p[1])} for p in prompts_negativos]
        ),
    }
    if mask_base_bytes:
        data_payload["mascara_base"] = base64.b64encode(mask_base_bytes).decode("utf-8")
    if mask_ref_bytes:
        data_payload["mascara_ref"] = base64.b64encode(mask_ref_bytes).decode("utf-8")
    if box:
        data_payload["caja"] = json.dumps(box)
    if px_mm is not None:
        data_payload["px_mm"] = str(px_mm)

    response = requests.post(f"{API_BASE_URL}/segmentar-punto/", files=files, data=data_payload)

    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}"}

    data = response.json()
    if not data.get("success", True):
        return {"error": data.get("error", "Error en la segmentación por prompts")}

    img_bytes_final = base64.b64decode(data["imagen_procesada"])
    img = Image.open(BytesIO(img_bytes_final)).convert("RGB")

    result = {
        "img_bytes": img_bytes_final,
        "img": img,
    }

    if data.get("mascara"):
        result["mask_bytes"] = base64.b64decode(data["mascara"])
    if data.get("medidas"):
        result["medidas"] = data["medidas"]
    if data.get("etiqueta_inferida"):
        result["etiqueta_inferida"] = data["etiqueta_inferida"]

    return result


def segmentar_partes_automatico(
    image_file,
    img_bytes: bytes,
    mask_trilobite_bytes: bytes,
    px_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Llama al backend para segmentar cefalón/tórax/pigidio y lóbulos automáticamente.

    Devuelve:
      {
        "resultados_long":  [{"label", "box", "score", "img", "img_bytes", "mask_bytes", "medidas"}, ...],
        "resultados_trans": [...],
      }
    o {"error": "..."} si falla.
    """
    files = {"file": (image_file.name, img_bytes, image_file.type)}
    data_payload: Dict[str, Any] = {
        "mascara_trilobite": base64.b64encode(mask_trilobite_bytes).decode(),
    }
    if px_mm is not None:
        data_payload["px_mm"] = str(px_mm)

    response = requests.post(
        f"{API_BASE_URL}/segmentar-partes-automatico/",
        files=files,
        data=data_payload,
    )

    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}"}

    data = response.json()
    if not data.get("success"):
        return {"error": data.get("error", "Error desconocido")}

    def _decode(resultados):
        decoded = []
        for r in resultados:
            entry: Dict[str, Any] = {
                "label":      r["label"],
                "box":        r["box"],
                "score":      r["score"],
                "medidas":    r.get("medidas"),
                "img":        None,
                "img_bytes":  None,
                "mask_bytes": None,
            }
            if r.get("img_b64"):
                entry["img_bytes"] = base64.b64decode(r["img_b64"])
                entry["img"] = Image.open(BytesIO(entry["img_bytes"])).convert("RGB")
            if r.get("mask_b64"):
                entry["mask_bytes"] = base64.b64decode(r["mask_b64"])
            decoded.append(entry)
        return decoded

    return {
        "resultados_long":  _decode(data["resultados_long"]),
        "resultados_trans": _decode(data["resultados_trans"]),
    }


def obtener_contorno(mask_bytes: bytes) -> Dict[str, Optional[object]]:
    """Calcula el contorno suavizado de una máscara en el backend."""
    data_payload = {
        "mascara": base64.b64encode(mask_bytes).decode("utf-8"),
    }

    response = requests.post(f"{API_BASE_URL}/obtener-contorno/", data=data_payload)
    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}"}

    data = response.json()
    if not data.get("success", True):
        return {"error": data.get("error", "Error al calcular el contorno")}

    contorno = [(int(p[0]), int(p[1])) for p in data.get("contorno", [])]
    return {"contorno": contorno}
