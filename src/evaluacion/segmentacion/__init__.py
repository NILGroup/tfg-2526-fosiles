"""Utilidades para evaluacion basica de segmentacion anatomica de trilobites."""

from .etiquetas_segmentacion import (
    CANONICAL_CLASS_KEYS,
    CANONICAL_CLASS_DISPLAY,
    LabelStudioSegmentationLoader,
)
from .evaluacion_segmentacion import (
    calcular_iou,
    evaluar_segmentacion_partes,
    resumir_metricas,
)

__all__ = [
    "CANONICAL_CLASS_KEYS",
    "CANONICAL_CLASS_DISPLAY",
    "LabelStudioSegmentationLoader",
    "calcular_iou",
    "evaluar_segmentacion_partes",
    "resumir_metricas",
]
