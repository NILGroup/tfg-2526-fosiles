"""Esquemas Pydantic de respuesta de la API: definen la estructura tipada
de las respuestas para los endpoints de regla, segmentación y errores."""

from pydantic import BaseModel
from typing import List, Optional

# Respuesta de error general
class RespuestaError(BaseModel):
    success: bool = False
    error: str
    detalles: Optional[str] = None
    
# Respuesta exitosa para el endpoint de procesamiento de regla
class RespuestaRegla(BaseModel):
    success: bool = True
    ratio_px_mm: float
    imagen_procesada: str
    escala_ref: Optional[dict] = None
    mensaje: str = "Cálculo exitoso"

# Respuesta para el endpoint de segmentación de trilobite
class RespuestaTrilobite(BaseModel):
    success: bool = True
    imagen_procesada: str
    mascara: str
    bbox: dict
    mensaje: str = "Segmentación exitosa"

# Respuesta para el endpoint de segmentación por punto
class RespuestaPunto(BaseModel):
    success: bool = True
    imagen_procesada: str
    mascara: Optional[str] = None
    medidas: Optional[dict] = None
    mensaje: str = "Segmentación por punto exitosa"

# Respuesta para el endpoint de segmentación de partes
# (Necesitamos que la respuesta de la segmentación de partes pueda enviar el nombre de la etiqueta (Cefalón, Tórax, etc.) al frontend)
class InfoMascara(BaseModel):
    id: int
    label: str # <--- Esto permitirá recibir "Cefalón", "Tórax", etc.
    img_procesada: str  # Imagen con el overlay de esa parte
    mascara: str        # Máscara en base64
    medidas: Optional[dict] = None
    score: float

class RespuestaPartes(BaseModel):
    success: bool = True
    resultados_long: List[InfoMascara]
    resultados_trans: List[InfoMascara]
    mensaje: str = "Segmentación de partes completada"