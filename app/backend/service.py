"""Servicios de backend que encapsulan la lógica de detección de regla y segmentación,
incluyendo métodos de procesado y composición de resultados para la API."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.deteccion_regla.regla import DetectorRegla
from src.deteccion_regla.puntos import AnalizadorRegla
from src.segmentacion.trilo_segment import TrilobiteSegmenter
from src.morfometria.morfometria import Medidor
from src.segmentacion.inferencia_etiquetas import inferir_etiqueta_por_mascara
from src.contorno.contorno import obtener_contorno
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
        medidor.calcular_ancho_alto(mask_uint8, px_mm)
        x, y, w, h = medidor.bbox

        # Medidas reales: líneas en la zona más ancha/alta de la máscara
        medidas_reales = medidor.calcular_medidas_mascara(mask_uint8, px_mm)

        bbox = {
            "ancho_px": float(w),
            "alto_px": float(h),
            "ancho_mm": float(medidas_reales["ancho_mm"]),
            "alto_mm": float(medidas_reales["alto_mm"]),
            "area_mm2": medidas_reales.get("area_mm2"),
            "perimetro_mm": medidas_reales.get("perimetro_mm"),
            "x_min": float(x),
            "y_min": float(y),
            "x_max": float(x + w),
            "y_max": float(y + h),
            "linea_ancho": medidas_reales["linea_ancho"],
            "linea_alto": medidas_reales["linea_alto"],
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
        mask_input: Optional[np.ndarray] = None,
        mask_base: Optional[np.ndarray] = None,
        box: Optional[List[float]] = None,
        px_mm: Optional[float] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]], Optional[str], Optional[str]]:
        """Segmenta usando múltiples prompts positivos/negativos y/o una caja.

        Devuelve (imagen_overlay, mascara_uint8, medidas, etiqueta_inferida, error).
        """

        try:
            if box and not positivos and not negativos:
                # Segmentación solo por caja: usar máscara con mayor score de SAM
                _, masks_pred, input_box, scores = self.segmentador.segmentar_por_caja(
                    img, box=box
                )
                best_idx = int(np.argmax(scores))
                mask = masks_pred[best_idx]
            else:
                mask_prompt_base = mask_input if mask_input is not None else mask_base
                _, mask, _ = self.segmentador.segmentar_por_prompts(
                    img,
                    positivos=positivos,
                    negativos=negativos,
                    mask_input=mask_prompt_base,
                    multimask_output=True,
                )

            mask_uint8 = ((mask > 0).astype(np.uint8)) * 255

            # Calcular medidas reales si se dispone de px_mm
            medidas = None
            if px_mm and px_mm > 0 and np.max(mask_uint8) > 0:
                medidor = Medidor()
                medidas = medidor.calcular_medidas_mascara(mask_uint8, px_mm)

            # Inferir etiqueta anatómica
            etiqueta_inferida = None
            if mask_base is not None and np.max(mask_uint8) > 0:
                etiqueta_inferida = inferir_etiqueta_por_mascara(mask_uint8, mask_base)
            elif mask_input is not None and np.max(mask_uint8) > 0:
                etiqueta_inferida = inferir_etiqueta_por_mascara(mask_uint8, mask_input)

            res_img = overlay_mask(img, mask, alpha=0.4)
            return res_img, mask_uint8, medidas, etiqueta_inferida, None
        except Exception as e:
            return None, None, None, None, str(e)

    def segmentar_partes_automatico(
        self,
        img: np.ndarray,
        mask_trilobite_bytes: bytes,
        px_mm: Optional[float] = None,
    ) -> dict:
        """Segmenta las partes anatómicas usando cajas automáticas por PCA.

        Enriquece cada resultado con overlay de imagen y medidas morfométricas.
        """
        from io import BytesIO
        from PIL import Image as _PIL
        from src.segmentacion.seg_partes.auto_partes import (
            segmentar_partes, COLORS_LONG, COLORS_TRANS,
        )

        mask_img = _PIL.open(BytesIO(mask_trilobite_bytes)).convert("L")
        mask_bool = np.array(mask_img) > 127
        resultado = segmentar_partes(self.segmentador, img, mask_bool, recortar_pleurales=True)

        def _enriquecer(resultados, colors):
            medidor = Medidor()
            enriched = []
            for r, color_hex in zip(resultados, colors):
                entry = {k: v for k, v in r.items() if k != "mask_bool"}
                mask_bool_part = r.get("mask_bool")
                if mask_bool_part is not None:
                    mask_u8 = (mask_bool_part.astype(np.uint8)) * 255
                    entry["mask_uint8"] = mask_u8
                    ri = int(color_hex[1:3], 16)
                    gi = int(color_hex[3:5], 16)
                    bi = int(color_hex[5:7], 16)
                    entry["img"] = overlay_mask(img, mask_u8, color=(ri, gi, bi), alpha=0.45)
                    if px_mm and px_mm > 0:
                        entry["medidas"] = medidor.calcular_medidas_mascara(mask_u8, px_mm)
                    else:
                        entry["medidas"] = None
                enriched.append(entry)
            return enriched

        resultado["resultados_long"]  = _enriquecer(resultado["resultados_long"],  COLORS_LONG)
        resultado["resultados_trans"] = _enriquecer(resultado["resultados_trans"], COLORS_TRANS)
        return resultado

    def obtener_contorno_mascara(
        self, mask_uint8: np.ndarray
    ) -> Tuple[Optional[List[Tuple[int, int]]], Optional[str]]:
        """Calcula el contorno suavizado de una máscara binaria y lo devuelve como lista de puntos."""
        if mask_uint8 is None or np.max(mask_uint8) == 0:
            return None, "Máscara vacía o inválida"

        contorno = obtener_contorno(mask_uint8)
        if contorno is None:
            return None, "No se pudo calcular el contorno"

        pts = [(int(p[0][0]), int(p[0][1])) for p in contorno]
        if len(pts) < 2:
            return None, "Contorno insuficiente"

        return pts, None
