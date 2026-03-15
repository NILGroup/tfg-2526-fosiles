import base64
import json
import time
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import requests
from PIL import Image

from .config import API_BASE_URL


# MODEL_WARMUP_RETRIES = 60
# MODEL_WARMUP_SLEEP_S = 2


# def _post_json_once(
#     endpoint: str,
#     files: Dict[str, Tuple[str, bytes, str]],
#     data: Optional[Dict[str, str]] = None,
#     timeout_s: int = 600,
# ) -> Dict[str, object]:
#     url = f"{API_BASE_URL}{endpoint}"
#     try:
#         response = requests.post(url, files=files, data=data, timeout=timeout_s)
#     except requests.RequestException as exc:
#         return {"error": f"Error de conexión: {exc}"}

#     if response.status_code != 200:
#         return {"error": f"HTTP {response.status_code}"}

#     try:
#         payload = response.json()
#     except ValueError:
#         return {"error": "Respuesta inválida del backend"}

#     if payload.get("success", True):
#         return {"payload": payload}

#     return {"error": str(payload.get("error", "Error del backend"))}


# def _wait_for_model_ready(max_wait_s: int = 600) -> Optional[str]:
#     """Espera a que SAM esté listo consultando /estado-modelo/."""
#     status_url = f"{API_BASE_URL}/estado-modelo/"
#     deadline = time.time() + max_wait_s

#     while time.time() < deadline:
#         try:
#             response = requests.get(status_url, timeout=10)
#         except requests.RequestException as exc:
#             return f"Error de conexión: {exc}"

#         if response.status_code == 200:
#             try:
#                 payload = response.json()
#             except ValueError:
#                 payload = {}
#             if payload.get("ready", False):
#                 return None
#             if payload.get("error"):
#                 return str(payload["error"])

#         time.sleep(MODEL_WARMUP_SLEEP_S)

#     return "El modelo tardó demasiado en inicializarse"


# def _post_json_with_warmup_retry(
#     endpoint: str,
#     files: Dict[str, Tuple[str, bytes, str]],
#     data: Optional[Dict[str, str]] = None,
#     timeout_s: int = 600,
# ) -> Dict[str, object]:
#     """
#     Ejecuta una tarea y, si SAM aún está inicializando, espera al modelo
#     y reintenta una sola vez. Evita repetir el mismo POST muchas veces.
#     """
#     first_try = _post_json_once(endpoint, files=files, data=data, timeout_s=timeout_s)
#     if first_try.get("payload"):
#         return first_try

#     error_msg = str(first_try.get("error", "Error del backend"))
#     if "Modelo SAM inicializ" not in error_msg:
#         return {"error": error_msg}

#     wait_error = _wait_for_model_ready(max_wait_s=MODEL_WARMUP_RETRIES * MODEL_WARMUP_SLEEP_S)
#     if wait_error:
#         return {"error": wait_error}

#     second_try = _post_json_once(endpoint, files=files, data=data, timeout_s=timeout_s)
#     if second_try.get("payload"):
#         return second_try

#     return {"error": str(second_try.get("error", "Error del backend"))}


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


def segmentar_punto(image_file, img_bytes: bytes, x: float, y: float) -> Dict[str, Optional[object]]:
    files = {"file": (image_file.name, img_bytes, image_file.type)}
    data_payload = {"x": str(x), "y": str(y)}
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


# def segmentar_mascaras_posibles(
#     image_file,
#     img_bytes: bytes,
#     max_mascaras: int = 8,
# ) -> Dict[str, Optional[object]]:
#     files = {"file": (image_file.name, img_bytes, image_file.type)}
#     data = {"max_mascaras": str(max_mascaras)}
#     result = _post_json_with_warmup_retry("/segmentar-mascaras/", files=files, data=data)
#     if result.get("error"):
#         return {"error": str(result["error"])}
#     payload = result["payload"]  # type: ignore[index]

#     overlay_bytes = base64.b64decode(payload["imagen_overlay"])
#     overlay_img = Image.open(BytesIO(overlay_bytes)).convert("RGB")
#     mascaras = payload.get("mascaras", [])

#     return {
#         "overlay_img": overlay_img,
#         "mascaras": mascaras,
#     }


# def refinar_mascara(
#     image_file,
#     img_bytes: bytes,
#     mascara: Dict[str, object],
#     prompts_positivos: List[Tuple[float, float]],
#     prompts_negativos: List[Tuple[float, float]],
# ) -> Dict[str, Optional[object]]:
#     files = {"file": (image_file.name, img_bytes, image_file.type)}

#     data = {
#         "mascara_seleccionada": str(mascara.get("mascara", "")),
#         "mascara_id": str(mascara.get("id", "mask_refined")),
#         "etiqueta": str(mascara.get("etiqueta", "Máscara refinada")),
#         "source": str(mascara.get("source", "manual")),
#         "prompts_positivos": json.dumps(
#             [{"x": float(p[0]), "y": float(p[1])} for p in prompts_positivos]
#         ),
#         "prompts_negativos": json.dumps(
#             [{"x": float(p[0]), "y": float(p[1])} for p in prompts_negativos]
#         ),
#     }
#     result = _post_json_with_warmup_retry("/refinar-mascara/", files=files, data=data)
#     if result.get("error"):
#         return {"error": str(result["error"])}
#     payload = result["payload"]  # type: ignore[index]

#     overlay_bytes = base64.b64decode(payload["imagen_overlay"])
#     overlay_img = Image.open(BytesIO(overlay_bytes)).convert("RGB")
#     mascara_refinada = payload.get("mascara")
#     if not mascara_refinada:
#         return {"error": "La respuesta no incluye máscara refinada"}

#     return {
#         "overlay_img": overlay_img,
#         "mascara": mascara_refinada,
#     }
