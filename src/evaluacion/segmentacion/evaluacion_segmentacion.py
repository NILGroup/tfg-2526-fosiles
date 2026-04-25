"""Evaluacion basica de segmentacion anatomica con IoU para trilobites."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.segmentacion.seg_partes.auto_partes import segmentar_partes
from src.segmentacion.trilo_segment import TrilobiteSegmenter

from .etiquetas_segmentacion import (
    CANONICAL_CLASS_DISPLAY,
    CANONICAL_CLASS_KEYS,
    SegmentationSample,
)


_PREDICTED_LABEL_TO_KEY = {
    "cefalon": "cefalon",
    "torax": "torax",
    "pigidio": "pigidio",
    "lobulo axial": "lobulo_axial",
    "lobulo pleural derecho": "lobulo_pleural_derecho",
    "lobulo pleural izquierdo": "lobulo_pleural_izquierdo",
}


def _strip_accents(text: str) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _normalize_text(text: str) -> str:
    value = _strip_accents(str(text)).lower().strip()
    return " ".join(value.split())


def calcular_iou(mask_gt: np.ndarray, mask_pred: np.ndarray) -> float:
    gt = mask_gt > 0
    pred = mask_pred > 0

    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()

    if union == 0:
        return 1.0
    return float(intersection / union)


@dataclass
class EvaluationOutput:
    """Salida completa de la evaluacion."""

    df_por_clase: pd.DataFrame
    df_por_imagen: pd.DataFrame
    detalles: List[dict]


def _segmentar_partes_automatico(segmentador: TrilobiteSegmenter, image_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    _, masks_pred, input_box, scores = segmentador.segmentar_por_caja(image_rgb)
    trilobite_mask, _ = segmentador.seleccionar_mejor_mascara_ponderada(masks_pred, scores, input_box)

    trilobite_bool = trilobite_mask.astype(bool)
    resultado = segmentar_partes(segmentador, image_rgb, trilobite_bool, recortar_pleurales=True)

    pred_masks: Dict[str, np.ndarray] = {
        class_key: np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        for class_key in CANONICAL_CLASS_KEYS
    }
    pred_masks["trilobite"] = trilobite_bool.astype(np.uint8)

    for entry in resultado["resultados_long"] + resultado["resultados_trans"]:
        raw_label = entry.get("label", "")
        key = _PREDICTED_LABEL_TO_KEY.get(_normalize_text(raw_label))
        if not key:
            continue

        mask_bool = entry.get("mask_bool")
        if mask_bool is not None:
            pred_masks[key] = (mask_bool > 0).astype(np.uint8)

    return pred_masks


def evaluar_segmentacion_partes(
    samples: List[SegmentationSample],
    checkpoint_path: str = "models/sam_vit_h_4b8939.pth",
    model_type: str = "vit_h",
    device: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> EvaluationOutput:
    """Evalua IoU por clase comparando GT de Label Studio vs auto_partes."""
    if max_samples is not None:
        samples = samples[: int(max_samples)]

    segmentador = TrilobiteSegmenter(
        checkpoint_path=checkpoint_path,
        model_type=model_type,
        device=device,
    )

    rows_clase: List[dict] = []
    rows_imagen: List[dict] = []
    detalles: List[dict] = []

    for sample in tqdm(samples, desc="Evaluando segmentacion de partes"):
        image_bgr = cv2.imread(sample.ruta_imagen_abs)
        if image_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        pred_masks = _segmentar_partes_automatico(segmentador, image_rgb)

        ious_por_clase = {}
        for class_key in CANONICAL_CLASS_KEYS:
            iou = calcular_iou(sample.gt_masks[class_key], pred_masks[class_key])
            ious_por_clase[class_key] = iou
            rows_clase.append(
                {
                    "image_id": sample.image_id,
                    "especie": sample.especie,
                    "nombre_archivo": sample.nombre_archivo,
                    "ruta_imagen": sample.ruta_imagen_rel,
                    "clase": class_key,
                    "clase_display": CANONICAL_CLASS_DISPLAY[class_key],
                    "iou": iou,
                }
            )

        clases_partes = [
            "cefalon",
            "torax",
            "pigidio",
            "lobulo_axial",
            "lobulo_pleural_derecho",
            "lobulo_pleural_izquierdo",
        ]
        media_partes = float(np.mean([ious_por_clase[c] for c in clases_partes]))
        media_todas = float(np.mean(list(ious_por_clase.values())))

        rows_imagen.append(
            {
                "image_id": sample.image_id,
                "especie": sample.especie,
                "nombre_archivo": sample.nombre_archivo,
                "ruta_imagen": sample.ruta_imagen_rel,
                "iou_media_partes": media_partes,
                "iou_media_todas": media_todas,
                **{f"iou_{k}": v for k, v in ious_por_clase.items()},
            }
        )

        detalles.append(
            {
                "sample": sample,
                "image_rgb": image_rgb,
                "gt_masks": sample.gt_masks,
                "pred_masks": pred_masks,
                "ious": ious_por_clase,
                "iou_media_partes": media_partes,
            }
        )

    df_por_clase = pd.DataFrame(rows_clase)
    df_por_imagen = pd.DataFrame(rows_imagen)
    return EvaluationOutput(df_por_clase=df_por_clase, df_por_imagen=df_por_imagen, detalles=detalles)


def resumir_metricas(df_por_clase: pd.DataFrame) -> pd.DataFrame:
    """Resumen simple de IoU por clase para reporte cualitativo."""
    if df_por_clase.empty:
        return pd.DataFrame(columns=["clase", "n", "iou_media", "iou_mediana", "iou_std"])

    summary = (
        df_por_clase.groupby(["clase", "clase_display"], as_index=False)
        .agg(
            n=("iou", "count"),
            iou_media=("iou", "mean"),
            iou_mediana=("iou", "median"),
            iou_std=("iou", "std"),
        )
    )
    return summary.sort_values("iou_media", ascending=False).reset_index(drop=True)
