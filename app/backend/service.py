"""Servicios de backend que encapsulan la lógica de detección de regla y segmentación,
incluyendo métodos de procesado y composición de resultados para la API."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.deteccion_regla.regla import DetectorRegla
from src.deteccion_regla.puntos import AnalizadorRegla
from src.segmentacion.trilo_segment import TrilobiteSegmenter
from src.morfometria.morfometria import Medidor
from .utils import overlay_mask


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
        self, img: np.ndarray, px_mm: float
    ) -> Tuple[
        Optional[Dict[str, float]],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[str],
    ]:
        """Segmenta un trilobite en una imagen dada y calcula su ancho y alto automáticamente."""

        # Segmentación del trilobite
        _, masks_pred, input_box, scores = self.segmentador.segmentar_por_caja(img)
        best_mask_pred, _ = self.segmentador.seleccionar_mejor_mascara_ponderada(
            masks_pred, scores, input_box
        )

        mask_uint8 = ((best_mask_pred > 0).astype(np.uint8)) * 255
        
        if np.max(mask_uint8) == 0:
            return None, None, None, "No se pudo segmentar el trilobite"

        # --- INTEGRACIÓN DE MORFOMETRÍA ---
        medidor = Medidor()
        ancho_mm, alto_mm = medidor.calcular_ancho_alto(mask_uint8, px_mm)
        x, y, w, h = medidor.bbox
        
        bbox = {
            "ancho_px": float(w),
            "alto_px": float(h),
            "ancho_mm": float(ancho_mm),
            "alto_mm": float(alto_mm),
            "x_min": float(x),
            "y_min": float(y),
            "x_max": float(x + w),
            "y_max": float(y + h),
        }

        res_img = overlay_mask(img, best_mask_pred, alpha=0.4)
        return bbox, res_img, mask_uint8, None

    def segmentar_con_punto(
        self, img: np.ndarray, x: float, y: float, point_label: int = 1
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Segmenta usando un único punto proporcionado por el usuario, o ninguno."""

        try:
            _, mask, _, _ = self.segmentador.segmentar_por_punto(
                img,
                point=(x, y),
                point_label=point_label,
            )
            res_img = overlay_mask(img, mask, alpha=0.4)
            return res_img, None
        except Exception as e:
            return None, str(e)

    def segmentar_con_prompts(
        self,
        img: np.ndarray,
        positivos: List[Tuple[float, float]],
        negativos: List[Tuple[float, float]],
        mask_base: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Segmenta usando múltiples prompts positivos y negativos."""
        
        try:
            _, mask, _ = self.segmentador.segmentar_por_prompts(
                img,
                positivos=positivos,
                negativos=negativos,
                mask_input=mask_base,
                multimask_output=True,
            )
            res_img = overlay_mask(img, mask, alpha=0.4)
            return res_img, None
        except Exception as e:
            return None, str(e)
