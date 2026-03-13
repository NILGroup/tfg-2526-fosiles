from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.deteccion_regla.regla import DetectorRegla
from src.deteccion_regla.puntos import AnalizadorRegla
from src.segmentacion.trilo_segment import TrilobiteSegmenter
from .image_utils import overlay_mask


class BackendServices:
    def __init__(self, model_path: str) -> None:
        """Inicialización de las clases de detección y segmentación con el modelo compartido."""
        self.detector = DetectorRegla(model_path)
        self.analizador = AnalizadorRegla()
        self.segmentador = TrilobiteSegmenter(shared_model=self.detector.get_model())

    def procesar_regla(
        self, img: np.ndarray
    ) -> Tuple[
        Optional[float],
        Optional[np.ndarray],
        Optional[Dict[str, Any]],
        Optional[str],
        Optional[str],
    ]:
        """Procesa una imagen de regla y calcula el ratio px/mm."""

        # Detección de la regla
        _, mask, _, success, _ = self.detector.detectar(img)
        if not success:
            return None, None, None, "No se detectó ninguna regla", "El score de confianza fue muy bajo."
        
        # Cálculo del ratio px/mm
        px_mm, num_marcas = self.analizador.analizar(img, mask, visualizar=False)
        if num_marcas == 0:
            return None, None, "Regla detectada sin marcas legibles", ""

        # Cálculo de la escala de referencia para visualización
        escala_ref = self.analizador.calcular_escala_referencia(mask)

        res_img = overlay_mask(img, mask, alpha=0.3)
        return px_mm, res_img, escala_ref, None, None

    def segmentar_trilobite(
        self, img: np.ndarray
    ) -> Tuple[Optional[Dict[str, float]], Optional[np.ndarray], Optional[str]]:
        """Segmenta un trilobite en una imagen dada."""

        # Segmentación del trilobite
        _, masks_pred, input_box, scores = self.segmentador.segmentar_por_caja(img)
        best_mask_pred, _ = self.segmentador.seleccionar_mejor_mascara_ponderada(
            masks_pred, scores, input_box
        )

        # Cálculo de la bounding box del trilobite segmentado
        coords = np.column_stack(np.where(best_mask_pred > 0))
        if coords.size == 0:
            return None, None, "No se pudo segmentar el trilobite"

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        bbox = {
            "ancho_px": float(x_max - x_min),
            "alto_px": float(y_max - y_min),
        }

        res_img = overlay_mask(img, best_mask_pred, alpha=0.4)
        return bbox, res_img, None
