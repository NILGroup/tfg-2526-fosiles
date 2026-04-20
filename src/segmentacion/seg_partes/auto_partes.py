"""
Segmentación anatómica automática de trilobites por cajas.

A partir de la máscara general del trilobite se calculan automáticamente
cajas de interés usando PCA sobre la silueta. Esas cajas se envían a SAM
como prompts, sin necesidad de puntos manuales.

Dos niveles de clasificación:
  - Longitudinal: Cefalón / Tórax / Pigidio
  - Transversal:  Pleural izq. / Lóbulo axial / Pleural der.

Uso básico:
    from src.segmentacion.seg_partes.auto_partes import segmentar_partes
    resultados = segmentar_partes(seg, image, mask_bool)
"""

from typing import Optional
import numpy as np

# ── Configuración por defecto ─────────────────────────────────────────────────

# Fronteras fraccionales [0..1] a lo largo del eje longitudinal
SPLITS_LONG = [0.0, 0.30, 0.72, 1.0]
LABELS_LONG = ["Cefalón", "Tórax", "Pigidio"]
COLORS_LONG = ["#e74c3c", "#2ecc71", "#3498db"]

# Fronteras fraccionales a lo largo del eje transversal
SPLITS_TRANS = [0.0, 0.35, 0.65, 1.0]
LABELS_TRANS = ["Pleural izq.", "Lóbulo axial", "Pleural der."]
COLORS_TRANS = ["#9b59b6", "#f39c12", "#1abc9c"]

DEFAULT_PADDING = 8  # píxeles de margen extra en cada caja


# ── Funciones principales ─────────────────────────────────────────────────────

def compute_pca_axes(mask_bool: np.ndarray) -> tuple:
    """
    Calcula el centroide y los ejes principales de una máscara binaria mediante PCA.

    Args:
        mask_bool: Array 2-D booleano (H × W).

    Returns:
        (centroid, main_axis, perp_axis)
        - centroid:  [cx, cy] en coordenadas de imagen.
        - main_axis: vector unitario del eje de mayor varianza (longitudinal).
        - perp_axis: vector unitario del eje de menor varianza (transversal).
    """
    ys, xs = np.where(mask_bool)
    coords = np.column_stack([xs, ys]).astype(float)
    centroid = coords.mean(axis=0)
    centered = coords - centroid
    cov = np.cov(centered.T)
    _, eigenvectors = np.linalg.eigh(cov)
    # eigh ordena eigenvalores ascendente → último = mayor varianza
    main_axis = eigenvectors[:, -1]
    perp_axis = eigenvectors[:, 0]
    return centroid, main_axis, perp_axis


def compute_boxes_along_axis(
    mask_bool: np.ndarray,
    axis: np.ndarray,
    centroid: np.ndarray,
    splits: list,
    padding: int = DEFAULT_PADDING,
) -> list:
    """
    Divide la máscara en franjas proyectando sus píxeles sobre un eje dado
    y devuelve una caja alineada con los ejes de imagen para cada franja.

    Args:
        mask_bool: Array 2-D booleano (H × W).
        axis:      Vector unitario (2,) — dirección de la proyección.
        centroid:  Centro de referencia [cx, cy].
        splits:    Fronteras fraccionales, p. ej. [0.0, 0.30, 0.72, 1.0].
                   Genera len(splits)-1 cajas.
        padding:   Píxeles de margen extra en cada caja.

    Returns:
        Lista de [x1, y1, x2, y2] (int) o None si la franja está vacía.
    """
    ys, xs = np.where(mask_bool)
    coords = np.column_stack([xs, ys]).astype(float)
    proj = (coords - centroid) @ axis

    p_min, p_max = proj.min(), proj.max()
    p_range = p_max - p_min
    if p_range == 0:
        return [None] * (len(splits) - 1)

    H, W = mask_bool.shape
    boxes = []
    for i in range(len(splits) - 1):
        lo = p_min + splits[i] * p_range
        hi = p_min + splits[i + 1] * p_range
        last = i == len(splits) - 2
        region = (proj >= lo) & (proj <= hi if last else proj < hi)

        if not region.any():
            boxes.append(None)
            continue

        xs_r, ys_r = xs[region], ys[region]
        x1 = max(0,   int(xs_r.min()) - padding)
        y1 = max(0,   int(ys_r.min()) - padding)
        x2 = min(W-1, int(xs_r.max()) + padding)
        y2 = min(H-1, int(ys_r.max()) + padding)
        boxes.append([x1, y1, x2, y2])

    return boxes


def segmentar_partes_con_cajas(
    seg,
    image: np.ndarray,
    boxes: list,
    labels: list,
) -> list:
    """
    Llama a SAM una vez por caja y elige la mejor máscara candidata.

    Args:
        seg:    Instancia de TrilobiteSegmenter (con predictor ya disponible).
        image:  Imagen RGB (H × W × 3).
        boxes:  Lista de [x1, y1, x2, y2] o None.
        labels: Nombre de cada región (mismo orden que boxes).

    Returns:
        Lista de dicts con claves: label, box, mask_bool, score.
    """
    predictor = seg._get_predictor()
    predictor.set_image(image)

    resultados = []
    for label, box in zip(labels, boxes):
        if box is None:
            resultados.append({"label": label, "box": None, "mask_bool": None, "score": 0.0})
            continue

        box_np = np.asarray(box, dtype=np.float32)
        masks, scores, _ = predictor.predict(
            box=box_np[None, :],
            multimask_output=True,
        )
        best_mask, best_score = seg.seleccionar_mejor_mascara_ponderada(masks, scores, box_np)
        resultados.append({
            "label":     label,
            "box":       box,
            "mask_bool": best_mask.astype(bool),
            "score":     float(best_score),
        })

    return resultados


def segmentar_partes(
    seg,
    image: np.ndarray,
    mask_bool: np.ndarray,
    splits_long: Optional[list] = None,
    splits_trans: Optional[list] = None,
    padding: int = DEFAULT_PADDING,
) -> dict:
    """
    Pipeline completo: a partir de imagen + máscara general, devuelve
    los resultados de los dos niveles de clasificación anatómica.

    Args:
        seg:          Instancia de TrilobiteSegmenter.
        image:        Imagen RGB (H × W × 3) como np.ndarray.
        mask_bool:    Máscara booleana del trilobite (H × W).
        splits_long:  Fronteras longitudinales (por defecto SPLITS_LONG).
        splits_trans: Fronteras transversales (por defecto SPLITS_TRANS).
        padding:      Píxeles de margen extra en las cajas.

    Returns:
        {
          "centroid":   [cx, cy],
          "main_axis":  np.ndarray (2,),
          "perp_axis":  np.ndarray (2,),
          "boxes_long":  [[x1,y1,x2,y2], ...],
          "boxes_trans": [[x1,y1,x2,y2], ...],
          "resultados_long":  [{"label", "box", "mask_bool", "score"}, ...],
          "resultados_trans": [{"label", "box", "mask_bool", "score"}, ...],
        }
    """
    splits_long  = splits_long  or SPLITS_LONG
    splits_trans = splits_trans or SPLITS_TRANS

    centroid, main_axis, perp_axis = compute_pca_axes(mask_bool)

    boxes_long  = compute_boxes_along_axis(mask_bool, main_axis, centroid, splits_long,  padding)
    boxes_trans = compute_boxes_along_axis(mask_bool, perp_axis, centroid, splits_trans, padding)

    resultados_long  = segmentar_partes_con_cajas(seg, image, boxes_long,  LABELS_LONG)
    resultados_trans = segmentar_partes_con_cajas(seg, image, boxes_trans, LABELS_TRANS)

    return {
        "centroid":        centroid,
        "main_axis":       main_axis,
        "perp_axis":       perp_axis,
        "boxes_long":      boxes_long,
        "boxes_trans":     boxes_trans,
        "resultados_long":  resultados_long,
        "resultados_trans": resultados_trans,
    }
