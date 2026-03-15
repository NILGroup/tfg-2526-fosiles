from pydantic import BaseModel
from typing import List, Optional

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


class MascaraCandidata(BaseModel):
    id: str
    etiqueta: str
    score: float
    area_px: int
    bbox_xyxy: dict
    source: Optional[str] = None
    mascara: str


class RespuestaMascaras(BaseModel):
    success: bool = True
    imagen_overlay: str
    mascaras: List[MascaraCandidata]
    mensaje: str = "Máscaras candidatas generadas"


class RespuestaPunto(BaseModel):
    success: bool = True
    imagen_procesada: str
    mensaje: str = "Segmentación por punto exitosa"

class RespuestaRefinarMascara(BaseModel):
    success: bool = True
    imagen_overlay: str
    mascara: MascaraCandidata
    mensaje: str = "Máscara refinada"
