import os
import sys
from pathlib import Path
from threading import Lock
from typing import Optional, Union

from fastapi import FastAPI, File, HTTPException, UploadFile

from .image_utils import decode_image, encode_jpg_base64
from .schemas import RespuestaError, RespuestaExito, RespuestaTrilobite


def _ensure_project_root_on_path() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    return project_root


PROJECT_ROOT = _ensure_project_root_on_path()
MODEL_PATH = str(PROJECT_ROOT / "models" / "sam_vit_h_4b8939.pth")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")

from .service import BackendServices


_services: Optional[BackendServices] = None
_services_lock = Lock()


def get_services() -> BackendServices:
    global _services
    if _services is not None:
        return _services

    with _services_lock:
        if _services is not None:
            return _services
        _services = BackendServices(MODEL_PATH)
        return _services


def create_app() -> FastAPI:
    app = FastAPI(title="TFG Fósiles")

    @app.get("/")
    def read_root():
        """Endpoint raíz para verificar que la API está funcionando."""
        return {"message": "API de TFG Fósiles."}

    @app.post(
        "/procesar-regla/",
        response_model=RespuestaExito,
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
            px_mm, res_img, escala_ref, error, detalles = get_services().procesar_regla(img)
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
            bbox, res_img, error = get_services().segmentar_trilobite(img)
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

    return app
