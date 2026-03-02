#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

# Bootstrap de ruta del repo para poder importar `src.*` desde cualquier cwd.
REPO_ROOT = Path(__file__).resolve().parents[3]
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.segmentacion.trilo_segment import TrilobiteSegmenter


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint8)) * 255


def make_overlay(image_rgb: np.ndarray, mask_bool: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay simple (rojo) para visualizar una mascara sobre la imagen."""
    overlay = image_rgb.copy().astype(np.float32)
    color = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color
    return overlay.astype(np.uint8)


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def safe_bbox(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 4:
        return ",".join(str(int(x)) for x in value)
    return str(value)


def export_masks(
    image_path: Path,
    checkpoint: str,
    out_dir: Path,
    points_per_side: int,
    pred_iou_thresh: float,
    stability_score_thresh: float,
    min_mask_region_area: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks"
    overlays_dir = out_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    seg = TrilobiteSegmenter(checkpoint_path=checkpoint)
    anns = seg.generar_mascaras_automaticas(
        str(image_path),
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
    )
    if anns is None:
        raise RuntimeError("SAM devolvio None al generar mascaras.")

    # Imagen original en RGB para overlays.
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Orden estable por area descendente para inspeccion.
    anns_sorted = sorted(anns, key=lambda a: int(a.get("area", 0)), reverse=True)
    rows = []

    for idx, ann in enumerate(anns_sorted):
        mask = ann["segmentation"].astype(bool)
        mask_id = f"m{idx:04d}"

        mask_png = masks_dir / f"{mask_id}.png"
        overlay_png = overlays_dir / f"{mask_id}.png"

        cv2.imwrite(str(mask_png), mask_to_uint8(mask))
        overlay_rgb = make_overlay(image_rgb, mask, alpha=0.45)
        cv2.imwrite(str(overlay_png), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

        rows.append(
            {
                "mask_id": mask_id,
                "rank_area_desc": idx,
                "area": int(ann.get("area", int(np.count_nonzero(mask)))),
                "predicted_iou": safe_float(ann.get("predicted_iou")),
                "stability_score": safe_float(ann.get("stability_score")),
                "bbox_xywh": safe_bbox(ann.get("bbox")),
                "crop_box_xywh": safe_bbox(ann.get("crop_box")),
                "mask_path": str(mask_png),
                "overlay_path": str(overlay_png),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "masks_metadata.csv"
    df.to_csv(csv_path, index=False)

    # Guardamos tambien una copia de la imagen original.
    cv2.imwrite(str(out_dir / "original.png"), image_bgr)
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exporta todas las mascaras SAM de una imagen (PNG + CSV de metadatos)."
    )
    p.add_argument("--image", required=True, help="Ruta a la imagen de entrada.")
    p.add_argument(
        "--checkpoint",
        default="src/segmentacion/sam_vit_h_4b8939.pth",
        help="Ruta al checkpoint de SAM.",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Directorio de salida. Si se omite: src/segmentacion/seg_partes/mask_exports/<stem>/",
    )
    p.add_argument("--points-per-side", type=int, default=24)
    p.add_argument("--pred-iou-thresh", type=float, default=0.80)
    p.add_argument("--stability-score-thresh", type=float, default=0.88)
    p.add_argument("--min-mask-region-area", type=int, default=120)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"No existe la imagen: {image_path}")

    if args.out_dir is None:
        out_dir = Path("src/segmentacion/seg_partes/mask_exports") / image_path.stem
    else:
        out_dir = Path(args.out_dir)

    csv_path = export_masks(
        image_path=image_path,
        checkpoint=args.checkpoint,
        out_dir=out_dir,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area,
    )

    print(f"Export completado en: {out_dir}")
    print(f"Metadatos: {csv_path}")
    print("Columnas clave para elegir mascaras: mask_id, area, predicted_iou, stability_score.")


if __name__ == "__main__":
    main()
