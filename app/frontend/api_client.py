"""Cliente HTTP del frontend: envía imágenes y prompts al backend y transforma
las respuestas en objetos listos para mostrar en la interfaz."""

import base64
import json
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple
import requests
from PIL import Image

from .config import API_BASE_URL


# --- Funciones de serialización del estado ---

def serializar_estado(session_state) -> dict:
    """Serializa el estado relevante de la sesión a un dict JSON-compatible."""
    datos = {}

    # Ratio y escala
    datos["ratio"] = session_state.get("ratio")
    datos["escala_ref"] = session_state.get("escala_ref")

    # Bbox del trilobite
    datos["bbox"] = session_state.get("bbox")

    # Mediciones manuales
    mediciones = session_state.get("mediciones", [])
    datos["mediciones"] = [
        {
            "p1": list(m["p1"]),
            "p2": list(m["p2"]),
            "label": m["label"],
            "dist_mm": m["dist_mm"],
        }
        for m in mediciones
    ]

    # Máscaras generadas (sin PIL Images, con bytes en base64)
    mascaras = session_state.get("mascaras_generadas", [])
    datos["mascaras"] = []
    for m in mascaras:
        entrada = {
            "id": m.get("id"),
            "label": m.get("label"),
            "n_pos": m.get("n_pos", 0),
            "n_neg": m.get("n_neg", 0),
            "medidas": m.get("medidas"),
        }
        if m.get("box"):
            entrada["box"] = m["box"]
        if m.get("mask_bytes"):
            entrada["mask_b64"] = base64.b64encode(m["mask_bytes"]).decode("utf-8")
        if m.get("img_bytes"):
            entrada["img_b64"] = base64.b64encode(m["img_bytes"]).decode("utf-8")
        datos["mascaras"].append(entrada)

    # Máscara del trilobite completo e imagen de regla
    if session_state.get("mask_trilobite_bytes"):
        datos["mask_trilobite_b64"] = base64.b64encode(
            session_state["mask_trilobite_bytes"]
        ).decode("utf-8")
    if session_state.get("img_regla_bytes"):
        datos["img_regla_b64"] = base64.b64encode(
            session_state["img_regla_bytes"]
        ).decode("utf-8")

    return datos


def deserializar_estado(datos: dict) -> dict:
    """Convierte un dict JSON en valores listos para restaurar en session_state."""
    estado = {}

    estado["ratio"] = datos.get("ratio")
    estado["escala_ref"] = datos.get("escala_ref")
    estado["bbox"] = datos.get("bbox")

    # Mediciones
    estado["mediciones"] = [
        {
            "p1": tuple(m["p1"]),
            "p2": tuple(m["p2"]),
            "label": m["label"],
            "dist_mm": m["dist_mm"],
        }
        for m in datos.get("mediciones", [])
    ]

    # Máscaras
    mascaras = []
    for m in datos.get("mascaras", []):
        entrada = {
            "id": m.get("id"),
            "label": m.get("label"),
            "n_pos": m.get("n_pos", 0),
            "n_neg": m.get("n_neg", 0),
            "medidas": m.get("medidas"),
        }
        if m.get("box"):
            entrada["box"] = m["box"]

        if m.get("img_b64"):
            img_bytes = base64.b64decode(m["img_b64"])
            entrada["img_bytes"] = img_bytes
            entrada["img"] = Image.open(BytesIO(img_bytes)).convert("RGB")
        else:
            entrada["img_bytes"] = None
            entrada["img"] = None

        if m.get("mask_b64"):
            entrada["mask_bytes"] = base64.b64decode(m["mask_b64"])
        else:
            entrada["mask_bytes"] = None

        mascaras.append(entrada)
    estado["mascaras_generadas"] = mascaras

    # Máscara trilobite e imagen regla
    if datos.get("mask_trilobite_b64"):
        estado["mask_trilobite_bytes"] = base64.b64decode(datos["mask_trilobite_b64"])
    if datos.get("img_regla_b64"):
        estado["img_regla_bytes"] = base64.b64decode(datos["img_regla_b64"])

    # Imagen de medición (reconstruir desde la primera máscara si existe)
    if mascaras and mascaras[0].get("img"):
        estado["img_medicion"] = mascaras[0]["img"]

    return estado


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

    return result
