from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Optional, Union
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
from src.segmentacion.trilo_segment import TrilobiteSegmenter
from src.morfometria.morfometria import Medidor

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

class RespuestaTrilobite(BaseModel):
    success: bool = True
    imagen_procesada: str
    bbox: dict # Contendrá {'ancho_px': ..., 'alto_px': ...}
    mensaje: str = "Segmentación exitosa"

class RespuestaMediciones(BaseModel):
    success: bool = True
    ancho_mm: float
    alto_mm: float
    imagen_visualizacion: str # El gráfico de Matplotlib en Base64
    mensaje: str = "Medición completada"

# ----------------------

app = FastAPI(title="TFG Fósiles")

# Carga del modelo al arrancar la API
MODEL_PATH = "src/segmentacion/sam_vit_h_4b8939.pth"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")

# Inicialización de las clases
detector = DetectorRegla(MODEL_PATH)
analizador = AnalizadorRegla()
segmentador = TrilobiteSegmenter(shared_model=detector.get_model())

@app.get("/")
def read_root():
    """
    Endpoint raíz.
    """
    return {"message": "API de TFG Fósiles."}


@app.post(
    "/procesar-regla/",
    response_model=RespuestaExito,
    responses={
        400: {"model": RespuestaError, "description": "Error de validación de imagen"},
        500: {"model": RespuestaError, "description": "Error interno del servidor"}
    }
)
async def procesar_regla(file: UploadFile = File(...)):
    """
    Procesa una imagen de fósil y detecta la regla.

    :param file: Imagen JPG o PNG del fósil.
    :returns ratio px/mm: El ratio calculado a partir de la regla detectada.
    :returns imagen_procesada: Imagen con la regla detectada superpuesta (en Base64).
    """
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
        _, mask, _, success, _ = detector.detectar(img)

        if not success:
            return RespuestaError(
                error="No se detectó ninguna regla",
                detalles="El score de confianza fue muy bajo."
            )

        # Cálculo de px/mm
        px_mm, num_marcas = analizador.analizar(img, mask, visualizar=False)

        if num_marcas == 0:
            return RespuestaError(
                error="Regla detectada sin marcas legibles",
                detalles=""
            )

        # Superposición de la imagen original y la máscara (para visualizar el resultado)
        mask_visual = img.copy()
        mask_visual[mask > 0] = [255, 204, 0]
        res_img = cv2.addWeighted(img, 0.7, mask_visual, 0.3, 0)

        # Conversión a Base64 para enviar la imagen por JSON
        _, buffer = cv2.imencode(".jpg", res_img)
        img_as_text = base64.b64encode(buffer).decode("utf-8")

        return RespuestaExito(
            ratio_px_mm=px_mm,
            imagen_procesada=img_as_text
        )

    except HTTPException as e:
        # Re-lanzar excepciones HTTP
        raise e
    except Exception as e:
        return HTTPException(status_code=500, detail=str(e))
    
@app.post(
    "/segmentar-trilobite/", 
    response_model=Union[RespuestaTrilobite, RespuestaError]
)
async def segmentar_trilobite(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Imagen inválida")

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Segmentación
        _, masks_pred, input_box, scores = segmentador.segmentar_por_caja(img)
        best_mask_pred, _ = segmentador.seleccionar_mejor_mascara_ponderada(masks_pred, scores, input_box)

        # Calcular dimensiones del BBox desde la máscara
        coords = np.column_stack(np.where(best_mask_pred > 0))
        if coords.size == 0:
            return RespuestaError(error="No se pudo segmentar el trilobite")
        
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        ancho_px = float(x_max - x_min)
        alto_px = float(y_max - y_min)

        # Visualización
        mask_visual = img.copy()
        mask_visual[best_mask_pred > 0] = [255, 204, 0] 
        res_img = cv2.addWeighted(img, 0.6, mask_visual, 0.4, 0)

        # Encoding
        _, buffer = cv2.imencode(".jpg", res_img)
        img_as_text = base64.b64encode(buffer).decode("utf-8")

        return RespuestaTrilobite(
            imagen_procesada=img_as_text,
            bbox={"ancho_px": ancho_px, "alto_px": alto_px}
        )

    except Exception as e:
        return RespuestaError(error=str(e))