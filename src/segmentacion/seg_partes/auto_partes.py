"""
Segmentación anatómica automática de trilobites por cajas.

A partir de la máscara general del trilobite se calculan automáticamente
cajas de interés usando PCA sobre la silueta. Esas cajas se envían a SAM
como prompts, sin necesidad de puntos manuales.

Dos niveles de clasificación:
  - Longitudinal: Cefalón / Tórax / Pigidio
    - Transversal:  Lóbulo pleural derecho / Lóbulo axial / Lóbulo pleural izquierdo

Uso básico:
    from src.segmentacion.seg_partes.auto_partes import segmentar_partes
    resultados = segmentar_partes(seg, image, mask_bool)
"""

from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── Configuración por defecto ─────────────────────────────────────────────────

# Fronteras fraccionales [0..1] a lo largo del eje longitudinal
SPLITS_LONG = [0.0, 0.30, 0.92, 1.0]
LABELS_LONG = ["Cefalón", "Tórax", "Pigidio"]
COLORS_LONG = ["#e74c3c", "#2ecc71", "#3498db"]

# Fronteras fraccionales a lo largo del eje transversal
SPLITS_TRANS = [0.0, 0.35, 0.65, 1.0]
LABELS_TRANS = ["Lóbulo pleural derecho", "Lóbulo axial", "Lóbulo pleural izquierdo"]
COLORS_TRANS = ["#9b59b6", "#f39c12", "#1abc9c"]

DEFAULT_PADDING = 40  # píxeles de margen extra en cada caja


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


def visualizar_cajas(
    image: np.ndarray,
    boxes: list,
    labels: list,
    colors: list,
    title: str = "Cajas propuestas",
    figsize: tuple = (8, 6),
) -> None:
    """
    Visualiza una lista de bounding boxes sobre la imagen.

    Args:
        image:  Imagen RGB (H × W × 3).
        boxes:  Lista de [x1, y1, x2, y2] o None.
        labels: Etiquetas asociadas a cada caja.
        colors: Color por caja (hex o nombre matplotlib).
        title:  Título de la figura.
        figsize: Tamaño de la figura en pulgadas.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)

    for box, label, color in zip(boxes, labels, colors):
        if box is None:
            continue

        x1, y1, x2, y2 = box
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        rect = patches.Rectangle(
            (x1, y1),
            width,
            height,
            linewidth=2,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x1,
            max(0, y1 - 4),
            label,
            fontsize=9,
            color="white",
            bbox={"facecolor": color, "edgecolor": "none", "pad": 2, "alpha": 0.9},
        )

    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def recortar_pleurales_al_torax(
    boxes_trans: list,
    boxes_long: list,
    thorax_index: int = 1,
    pleural_indices: tuple = (0, 2),
    extra_margen_superior: int = 0,
) -> list:
    """
    Recorta por arriba las cajas pleurales para que no invadan el cefalón.

    Toma como referencia la cota superior (`y1`) de la caja del tórax y la
    aplica a las cajas pleurales indicadas.

    Args:
        boxes_trans: Cajas transversales [izq., axial, der.].
        boxes_long:  Cajas longitudinales [cefalón, tórax, pigidio].
        thorax_index: Índice de la caja de tórax en boxes_long.
        pleural_indices: Índices de cajas pleurales en boxes_trans.
        extra_margen_superior: Ajuste extra en píxeles del corte superior.

    Returns:
        Nueva lista de cajas transversales recortadas.
    """
    if (
        boxes_long is None
        or thorax_index >= len(boxes_long)
        or boxes_long[thorax_index] is None
    ):
        return list(boxes_trans)

    y_corte = int(boxes_long[thorax_index][1]) + int(extra_margen_superior)
    clipped = list(boxes_trans)

    for idx in pleural_indices:
        if idx >= len(clipped) or clipped[idx] is None:
            continue

        x1, y1, x2, y2 = clipped[idx]
        nuevo_y1 = max(int(y1), y_corte)
        if nuevo_y1 >= int(y2):
            clipped[idx] = None
            continue
        clipped[idx] = [int(x1), nuevo_y1, int(x2), int(y2)]

    return clipped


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
    recortar_pleurales: bool = False,
    margen_recorte_pleurales: int = 0,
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
        recortar_pleurales: Si True, recorta por arriba pleural izq./der.
                    usando el inicio del tórax como límite.
        margen_recorte_pleurales: Ajuste adicional en píxeles del corte.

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

    if recortar_pleurales:
        boxes_trans = recortar_pleurales_al_torax(
            boxes_trans,
            boxes_long,
            extra_margen_superior=margen_recorte_pleurales,
        )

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
