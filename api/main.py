from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Union, Optional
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

app = FastAPI(title="TFG Fósiles")

# Carga del modelo al arrancar la API
MODEL_PATH = "src/segmentacion/sam_vit_h_4b8939.pth"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")

# Inicialización de las clases
detector = DetectorRegla(MODEL_PATH)
analizador = AnalizadorRegla()

@app.get("/")
def read_root():
    return {"message": "API de TFG Fósiles."}


@app.post("/procesar-regla/")
async def procesar_regla(file: UploadFile = File(...)):
    # Validación del tipo de archivo
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen JPG o PNG")

    try:
        # Leer los bytes del archivo subido
        contents = await file.read()
        
        # Convertir bytes a un array de numpy (formato OpenCV)
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")

        # Detección de la regla
        _, mask, score, success, _ = detector.detectar(img)

        if not success:
            return RespuestaError(
                error="No se detectó ninguna regla",
                detalles="El score de confianza fue muy bajo."
            )
        
        # Cálculo de la relación px/mm
        px_mm, num_marcas = analizador.analizar(img, mask, visualizar=False)
        
        if num_marcas == 0:
            return RespuestaError(
            error="Regla detectada sin marcas legibles",
            detalles=""
        )

        # Superposición de la imagen original y la máscara (para visualizar el resultado)
        mask_visual = img.copy()
        mask_visual[mask > 0] = [255, 204, 0] # Pintar máscara de rojo
        res_img = cv2.addWeighted(img, 0.7, mask_visual, 0.3, 0)

        # Conversión a Base64 para enviar la imagen por JSON
        _, buffer = cv2.imencode(".jpg", res_img)
        img_as_text = base64.b64encode(buffer).decode("utf-8")

        return RespuestaExito(
            ratio_px_mm=px_mm,
            imagen_procesada=img_as_text
        )

    except Exception as e:
        return {"success": False, "error": str(e)}