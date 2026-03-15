import os
import sys
import json
from pathlib import Path
from typing import Union, List, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

# Importar funciones para procesar imágenes y máscaras
from .image_utils import decode_image, decode_mask_base64, encode_jpg_base64, encode_mask_base64

# Esquemas de respuesta para la API
from .schemas import (
    MascaraCandidata,
    RespuestaError,
    RespuestaExito,
    RespuestaMascaras,
    RespuestaPunto,
    RespuestaRefinarMascara,
    RespuestaTrilobite,
)

# --- Configuración del proyecto y carga del modelo ---
def _ensure_project_root_on_path() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    return project_root

PROJECT_ROOT = _ensure_project_root_on_path()
MODEL_PATH = str(PROJECT_ROOT / "models" / "sam_vit_h_4b8939.pth")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")
# -----------------------------------------------------

# Importar servicios de backend
from .service import BackendServices
services = BackendServices(MODEL_PATH)

def _parse_points(raw: str) -> List[Tuple[float, float]]:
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

# Inicialización de la app
def create_app() -> FastAPI:
    app = FastAPI(title="TFG Fósiles")

    # --- ENDPOINT RAÍZ ------------------
    @app.get("/")
    def read_root():
        """Endpoint raíz para verificar que la API está funcionando."""
        return {"message": "API de TFG Fósiles."}

    # --- ENDPOINT REGLA ------------------
    @app.post(
        "/procesar-regla/",
        response_model=Union[RespuestaExito, RespuestaError],
        responses={
            400: {"model": RespuestaError, "description": "Error de validación de imagen"},
            500: {"model": RespuestaError, "description": "Error interno del servidor"},
        },
    )
    async def procesar_regla(file: UploadFile = File(...)):
        """Endpoint para procesar una imagen de regla y calcular el ratio px/mm."""

        # Validación del tipo de archivo
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="El archivo debe ser una imagen JPG o PNG")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            # Procesar la imagen usando los servicios de backend
            px_mm, res_img, escala_ref, error, detalles = services.procesar_regla(img)
            if error:
                return RespuestaError(error=error, detalles=detalles)

            return RespuestaExito(
                ratio_px_mm=px_mm,
                imagen_procesada=encode_jpg_base64(res_img),
                escala_ref=escala_ref,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    # --- ENDPOINT SEGMENTAR TRILOBITE ------------------
    @app.post(
        "/segmentar-trilobite/",
        response_model=Union[RespuestaTrilobite, RespuestaError],
    )
    async def segmentar_trilobite(file: UploadFile = File(...)):
        """Endpoint para segmentar un trilobite en una imagen dada."""

        # Validación del tipo de archivo
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            # Procesar la imagen usando los servicios de backend
            bbox, res_img, error = services.segmentar_trilobite(img)
            if error:
                return RespuestaError(error=error)

            return RespuestaTrilobite(
                imagen_procesada=encode_jpg_base64(res_img),
                bbox=bbox,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))

    # --- ENDPOINT SEGMENTAR CON PUNTO ------------------
    @app.post(
        "/segmentar-punto/",
        response_model=Union[RespuestaPunto, RespuestaError],
    )
    async def segmentar_punto(
        file: UploadFile = File(...),
        x: float = Form(...),
        y: float = Form(...)
    ):
        """Endpoint para segmentar a partir de un click en la imagen."""
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            res_img, error = services.segmentar_con_punto(img, x, y)
            if error or res_img is None:
                return RespuestaError(error=error or "Error desconocido")

            return RespuestaPunto(
                imagen_procesada=encode_jpg_base64(res_img),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))

    # # --- ENDPOINT SEGMENTAR MÁSCARAS -------------------
    # @app.post(
    #     "/segmentar-mascaras/",
    #     response_model=Union[RespuestaMascaras, RespuestaError],
    # )
    # async def segmentar_mascaras(
    #     file: UploadFile = File(...),
    #     max_mascaras: int = Form(8),
    # ):
    #     """Endpoint para generar máscaras candidatas para edición manual."""

    #     if file.content_type not in ["image/jpeg", "image/png"]:
    #         raise HTTPException(status_code=400, detail="Imagen inválida")

    #     try:
    #         contents = await file.read() # Leer el contenido del archivo subido
    #         img = decode_image(contents) # Decodificar la imagen a un array de NumPy

    #         # Procesar la imagen usando los servicios de backend
    #         masks, preview_img, error = services.segmentar_mascaras_candidatas(
    #             img, max_masks=max_mascaras
    #         )
    #         if error:
    #             return RespuestaError(error=error)
            
    #         if not masks or preview_img is None:
    #             return RespuestaError(error="No se generaron máscaras candidatas")

    #         payload_masks = [
    #             MascaraCandidata(
    #                 id=m["id"],
    #                 etiqueta=m["etiqueta"],
    #                 score=float(m["score"]),
    #                 area_px=int(m["area_px"]),
    #                 bbox_xyxy=m["bbox_xyxy"],
    #                 source=m.get("source"),
    #                 mascara=encode_mask_base64(m["mask"]),
    #             )
    #             for m in masks
    #         ]

    #         return RespuestaMascaras(
    #             imagen_overlay=encode_jpg_base64(preview_img),
    #             mascaras=payload_masks,
    #         )
    #     except ValueError as exc:
    #         raise HTTPException(status_code=400, detail=str(exc))
    #     except HTTPException:
    #         raise
    #     except Exception as exc:
    #         return RespuestaError(error=str(exc))

    # # --- ENDPOINT REFINAR MÁSCARA ----------------------
    # @app.post(
    #     "/refinar-mascara/",
    #     response_model=Union[RespuestaRefinarMascara, RespuestaError],
    # )
    # async def refinar_mascara(
    #     file: UploadFile = File(...),
    #     mascara_seleccionada: str = Form(...),
    #     mascara_id: str = Form("mask_refined"),
    #     etiqueta: str = Form("Máscara refinada"),
    #     source: str = Form("manual"),
    #     prompts_positivos: str = Form("[]"),
    #     prompts_negativos: str = Form("[]"),
    # ):
    #     """Endpoint para refinar una máscara seleccionada usando prompts positivos/negativos."""

    #     if file.content_type not in ["image/jpeg", "image/png"]:
    #         raise HTTPException(status_code=400, detail="Imagen inválida")

    #     try:
    #         contents = await file.read() # Leer el contenido del archivo subido
    #         img = decode_image(contents) # Decodificar la imagen a un array de NumPy

    #         selected_mask = decode_mask_base64(mascara_seleccionada)
    #         positivos = _parse_points(prompts_positivos)
    #         negativos = _parse_points(prompts_negativos)

    #         # Refinar la máscara usando los servicios de backend
    #         refined, preview_img, error = services.refinar_mascara_con_prompts(
    #             img=img,
    #             selected_mask=selected_mask,
    #             positivos=positivos,
    #             negativos=negativos,
    #         )
    #         if error or refined is None or preview_img is None:
    #             return RespuestaError(error=error or "No se pudo refinar la máscara")

    #         mask_payload = MascaraCandidata(
    #             id=mascara_id,
    #             etiqueta=etiqueta,
    #             score=float(refined["score"]),
    #             area_px=int(refined["area_px"]),
    #             bbox_xyxy=refined["bbox_xyxy"],
    #             source=source or "manual",
    #             mascara=encode_mask_base64(refined["mask"]),
    #         )
    #         return RespuestaRefinarMascara(
    #             imagen_overlay=encode_jpg_base64(preview_img),
    #             mascara=mask_payload,
    #         )
    #     except ValueError as exc:
    #         raise HTTPException(status_code=400, detail=str(exc))
    #     except HTTPException:
    #         raise
    #     except Exception as exc:
    #         return RespuestaError(error=str(exc))

    return app
