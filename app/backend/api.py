"""API FastAPI del proyecto: define endpoints para detectar regla y segmentar trilobites,
delegando el procesamiento en los servicios de backend y devolviendo respuestas tipadas."""

import os
import sys
from pathlib import Path
from typing import Union, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

# Importar funciones para procesar imágenes y máscaras
from .utils import (
    decode_image,
    encode_jpg_base64,
    encode_png_base64,
    parse_points,
    decode_png_base64_mask,
)

# Esquemas de respuesta de la API
from .schemas import (
    RespuestaError,
    RespuestaRegla,
    RespuestaTrilobite,
    RespuestaPunto
)

# --- Configuración del proyecto y carga del modelo -------------

# Añadir directorio raíz a sys.path para importar módulos
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

MODEL_PATH = str(project_root / "models" / "sam_vit_h_4b8939.pth")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")
# ----------------------------------------------------------------

# Importar servicios de backend
from .service import BackendServices
services = BackendServices(MODEL_PATH)

# Inicialización de la app
def create_app() -> FastAPI:
    app = FastAPI(title="TFG Fósiles")

    # --- ENDPOINT RAÍZ --------------------------
    @app.get("/")
    def read_root():
        """Endpoint raíz para verificar que la API está funcionando."""
        return {"message": "API de TFG Fósiles."}

    # --- ENDPOINT REGLA --------------------------
    @app.post(
        "/procesar-regla/",
        response_model=Union[RespuestaRegla, RespuestaError],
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

            return RespuestaRegla(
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
    async def segmentar_trilobite(
        file: UploadFile = File(...),
        px_mm: float = Form(...)
    ):
        """Endpoint para segmentar un trilobite en una imagen dada."""

        # Validación del tipo de archivo
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            # Procesar la imagen usando los servicios de backend
            bbox, res_img, mask, error = services.segmentar_trilobite(img, px_mm)
            if error:
                return RespuestaError(error=error)

            return RespuestaTrilobite(
                imagen_procesada=encode_jpg_base64(res_img),
                mascara=encode_png_base64(mask),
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
        x: Optional[float] = Form(None),
        y: Optional[float] = Form(None),
        point_label: int = Form(1),
        prompts_positivos: str = Form("[]"),
        prompts_negativos: str = Form("[]"),
        mascara_base: Optional[str] = Form(None),
    ):
        """Endpoint para segmentar con uno o varios prompts."""

        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        if point_label not in (0, 1):
            raise HTTPException(status_code=400, detail="point_label debe ser 0 (negativo) o 1 (positivo)")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            positivos = parse_points(prompts_positivos)
            negativos = parse_points(prompts_negativos)
            mask_base_np = None
            if mascara_base:
                mask_base_np = decode_png_base64_mask(mascara_base)

            if not positivos and not negativos and mask_base_np is None:
                if x is None or y is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Debes enviar x/y o listas prompts_positivos/prompts_negativos",
                    )
                res_img, error = services.segmentar_con_punto(img, x, y, point_label)
            else:
                res_img, error = services.segmentar_con_prompts(
                    img,
                    positivos,
                    negativos,
                    mask_base=mask_base_np,
                )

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

    return app
