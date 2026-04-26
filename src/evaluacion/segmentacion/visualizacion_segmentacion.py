"""Visualizaciones para inspeccion cualitativa de la evaluacion de segmentacion."""

from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from .etiquetas_segmentacion import CANONICAL_CLASS_DISPLAY


def _build_error_rgb(mask_gt: np.ndarray, mask_pred: np.ndarray) -> np.ndarray:
    gt = mask_gt > 0
    pred = mask_pred > 0

    comp = np.zeros((mask_gt.shape[0], mask_gt.shape[1], 3), dtype=np.uint8)

    tp = np.logical_and(gt, pred)
    fp = np.logical_and(pred, ~gt)
    fn = np.logical_and(~pred, gt)

    comp[tp] = [140, 191, 133]
    comp[fp] = [203, 82, 84]
    comp[fn] = [78, 121, 167]
    return comp


def mostrar_comparacion_clase(
    image_rgb: np.ndarray,
    mask_gt: np.ndarray,
    mask_pred: np.ndarray,
    titulo: str,
    iou: float,
) -> None:
    """Muestra imagen original y mapa de errores TP/FP/FN para una clase."""
    comp = _build_error_rgb(mask_gt, mask_pred)
    mask_err = np.any(comp > 0, axis=2)

    # Mezcla explicita para asegurar que la superposicion se vea en cualquier backend.
    overlay = image_rgb.astype(np.float32).copy()
    alpha = 0.70
    overlay[mask_err] = (1.0 - alpha) * overlay[mask_err] + alpha * comp[mask_err].astype(np.float32)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(image_rgb)
    ax[0].set_title("Imagen original")
    ax[0].axis("off")

    ax[1].imshow(overlay)
    ax[1].set_title(f"{titulo} superpuesto | IoU={iou:.3f}\nVerde=TP Rojo=FP Azul=FN")
    ax[1].axis("off")

    plt.tight_layout()
    plt.show()


def mostrar_resumen_ejemplo(detalle: dict, class_keys: List[str] | None = None) -> None:
    """Visualiza varias clases para un ejemplo concreto de evaluacion."""
    if class_keys is None:
        class_keys = [
            "trilobite",
            "cefalon",
            "torax",
            "pigidio",
            "lobulo_axial",
            "lobulo_pleural_derecho",
            "lobulo_pleural_izquierdo",
        ]

    image_rgb = detalle["image_rgb"]
    gt_masks: Dict[str, np.ndarray] = detalle["gt_masks"]
    pred_masks: Dict[str, np.ndarray] = detalle["pred_masks"]
    ious: Dict[str, float] = detalle["ious"]

    for class_key in class_keys:
        titulo = CANONICAL_CLASS_DISPLAY[class_key]
        mostrar_comparacion_clase(
            image_rgb,
            gt_masks[class_key],
            pred_masks[class_key],
            titulo=titulo,
            iou=ious[class_key],
        )
