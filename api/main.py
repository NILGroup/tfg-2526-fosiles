from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Optional
import cv2
import numpy as np
import os
import sys
import base64

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from src.deteccion_regla.regla import DetectorRegla
from src.deteccion_regla.puntos import AnalizadorRegla

# ------ Schemas ------

class RespuestaExito(BaseModel):
    success: bool = True
    ratio_px_mm: float
    imagen_procesada: str
    mensaje: str = "Cálculo exitoso"

class RespuestaError(BaseModel):
    success: bool = False
    error: str
    detalles: Optional[str] = None

# ----------------------

app = FastAPI(
    title="TFG Fósiles",
    description="API para medir fósiles usando la regla y segmentación automática",
    version="1.0.0"
)

# Carga del modelo al arrancar la API
MODEL_PATH = "src/segmentacion/sam_vit_h_4b8939.pth"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")

# Inicialización de las clases
detector = DetectorRegla(MODEL_PATH)
analizador = AnalizadorRegla()

@app.get("/", tags=["General"])
def read_root():
    """
    Endpoint raíz para verificar que la API está activa.
    """
    return {"message": "API de TFG Fósiles."}


@app.post(
    "/procesar-regla/",
    response_model=RespuestaExito,
    responses={
        400: {"model": RespuestaError, "description": "Error de validación de imagen"},
        500: {"model": RespuestaError, "description": "Error interno del servidor"}
    },
    tags=["Regla"]
)
async def procesar_regla(file: UploadFile = File(...)):
    """
    Procesa una imagen de fósil y detecta la regla.

    - **file**: Imagen JPG o PNG del fósil.
    - Devuelve: ratio px/mm y la imagen procesada en Base64.
    """
    # Validación del tipo de archivo
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen JPG o PNG")

    try:
        # Leer bytes y decodificar imagen
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")

        # Detección de la regla
        _, mask, score, success, _ = detector.detectar(img)
        if not success:
            raise HTTPException(status_code=400, detail="No se detectó ninguna regla")

        # Cálculo de px/mm
        px_mm, num_marcas = analizador.analizar(img, mask, visualizar=False)
        if num_marcas == 0:
            raise HTTPException(status_code=400, detail="Regla detectada sin marcas legibles")

        # Superposición de máscara
        mask_visual = img.copy()
        mask_visual[mask > 0] = [255, 204, 0]
        res_img = cv2.addWeighted(img, 0.7, mask_visual, 0.3, 0)

        # Convertir a Base64
        _, buffer = cv2.imencode(".jpg", res_img)
        img_as_text = base64.b64encode(buffer).decode("utf-8")

        return RespuestaExito(
            ratio_px_mm=px_mm,
            imagen_procesada=img_as_text
        )

    except HTTPException as e:
        # Re-lanzar excepciones HTTP para Swagger
        raise e
    except Exception as e:
        # Errores inesperados
        raise HTTPException(status_code=500, detail=str(e))
