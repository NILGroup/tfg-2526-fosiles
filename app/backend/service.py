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

        # Perfilado de la regla para obtener ratio y marcas reales
        roi_gray, h, w = self.analizador._calcular_roi(img, mask)
        if roi_gray is None:
            return None, None, None, "No se pudo extraer la región de la regla", ""

        es_horizontal = self.analizador._determinar_orientacion(h, w)
        perfil = self.analizador._obtener_perfil(roi_gray, es_horizontal)
        peaks = self.analizador._encontrar_picos(perfil)
        if len(peaks) < 2:
            return None, None, None, "Regla detectada sin marcas legibles", ""

        distancias = np.diff(peaks)
        px_mm = float(np.median(distancias))

        # Elegir el par de marcas consecutivas más representativo de 1 mm
        idx_par = int(np.argmin(np.abs(distancias - px_mm)))
        p1 = int(peaks[idx_par])
        p2 = int(peaks[idx_par + 1])

        bbox = self.analizador._obtener_bbox(mask)
        if bbox is None:
            return None, None, None, "No se pudo ubicar la regla en la imagen", ""

        x_min, x_max, y_min, y_max = bbox
        escala_ref: Dict[str, Any] = {
            "orientation": "horizontal" if es_horizontal else "vertical",
            "x_min": int(x_min),
            "x_max": int(x_max),
            "y_min": int(y_min),
            "y_max": int(y_max),
        }
        if es_horizontal:
            escala_ref["mark_1"] = {"x": int(x_min + p1)}
            escala_ref["mark_2"] = {"x": int(x_min + p2)}
        else:
            escala_ref["mark_1"] = {"y": int(y_min + p1)}
            escala_ref["mark_2"] = {"y": int(y_min + p2)}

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
