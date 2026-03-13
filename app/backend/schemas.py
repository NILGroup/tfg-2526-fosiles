from pydantic import BaseModel
from typing import Optional

# Respuesta de error general
class RespuestaError(BaseModel):
    success: bool = False
    error: str
    detalles: Optional[str] = None
    
# Respuesta exitosa para el endpoint de procesamiento de regla
class RespuestaExito(BaseModel):
    success: bool = True
    ratio_px_mm: float
    imagen_procesada: str
    escala_ref: Optional[dict] = None
    mensaje: str = "Cálculo exitoso"

# Respuesta para el endpoint de segmentación de trilobite
class RespuestaTrilobite(BaseModel):
    success: bool = True
    imagen_procesada: str
    bbox: dict
    mensaje: str = "Segmentación exitosa"
