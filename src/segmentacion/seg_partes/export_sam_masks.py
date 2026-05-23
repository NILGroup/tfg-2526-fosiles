"""Script para exportar mascaras SAM generadas en el pipeline de segmentacion de partes, con metadatos y visualizaciones."""

import argparse
from pathlib import Path
from typing import Any
from dataclasses import dataclass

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


@dataclass
class PipelineConfig:
    roi_margin: int = 35
    min_inside: float = 0.92
    min_rel_area: float = 0.015
    max_rel_area: float = 0.80
    consensus_iou_thr: float = 0.60
    dedup_iou_thr: float = 0.75
    n_bg_points: int = 2
    points_per_side: int = 24
    pred_iou_thresh: float = 0.80
    stability_score_thresh: float = 0.88
    min_mask_region_area: int = 120


def clean_body_mask(mask_bool: np.ndarray) -> np.ndarray:
    mask_u8 = (mask_bool.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if n <= 1:
        return cleaned > 0
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest


def bbox_from_mask(mask_bool: np.ndarray, margin: int):
    ys, xs = np.where(mask_bool)
    if xs.size == 0:
        raise ValueError("Mascara vacia")
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    h, w = mask_bool.shape
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(w - 1, x2 + margin)
    y2 = min(h - 1, y2 + margin)
    return int(x1), int(y1), int(x2), int(y2)


def crop_by_bbox(image_rgb: np.ndarray, mask_bool: np.ndarray, bbox):
    x1, y1, x2, y2 = bbox
    return image_rgb[y1 : y2 + 1, x1 : x2 + 1], mask_bool[y1 : y2 + 1, x1 : x2 + 1]


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return 0.0 if union == 0 else float(inter / union)


def overlap_inside_ratio(candidate: np.ndarray, body_mask: np.ndarray) -> float:
    inside = np.logical_and(candidate, body_mask).sum()
    area = candidate.sum()
    return 0.0 if area == 0 else float(inside / area)


def body_axis_projection(body_mask: np.ndarray):
    ys, xs = np.where(body_mask)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    center = pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    proj = (pts - center) @ axis
    return axis, center, float(proj.min()), float(proj.max())


def build_point_prompts_from_roi(roi_body: np.ndarray, n_bg_points: int = 2):
    axis, center, pmin, pmax = body_axis_projection(roi_body)
    ys, xs = np.where(roi_body)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    proj = (pts - center) @ axis
    pos = (proj - pmin) / (pmax - pmin + 1e-8)

    targets = [0.18, 0.55, 0.86]
    pos_points = []
    for t in targets:
        idx = int(np.argmin(np.abs(pos - t)))
        p = pts[idx]
        pos_points.append([float(p[0]), float(p[1])])

    h, w = roi_body.shape
    bg_candidates = np.array(
        [
            [0.03 * w, 0.03 * h],
            [0.97 * w, 0.03 * h],
            [0.03 * w, 0.97 * h],
            [0.97 * w, 0.97 * h],
            [0.50 * w, 0.03 * h],
            [0.50 * w, 0.97 * h],
        ],
        dtype=np.float64,
    )
    neg_points = []
    for p in bg_candidates:
        x, y = int(np.clip(p[0], 0, w - 1)), int(np.clip(p[1], 0, h - 1))
        if not roi_body[y, x]:
            neg_points.append([float(x), float(y)])
        if len(neg_points) >= n_bg_points:
            break
    return pos_points, neg_points


def candidates_auto(seg: TrilobiteSegmenter, roi_img: np.ndarray, cfg: PipelineConfig):
    gen = seg._get_mask_generator(
        points_per_side=cfg.points_per_side,
        pred_iou_thresh=cfg.pred_iou_thresh,
        stability_score_thresh=cfg.stability_score_thresh,
        min_mask_region_area=cfg.min_mask_region_area,
    )
    anns = gen.generate(roi_img)
    return [
        {
            "segmentation": a["segmentation"].astype(bool),
            "score": float(a.get("predicted_iou", 0.0)),
            "source": "auto",
            "predicted_iou": safe_float(a.get("predicted_iou")),
            "stability_score": safe_float(a.get("stability_score")),
            "bbox_xywh": safe_bbox(a.get("bbox")),
        }
        for a in anns
    ]


def candidates_points(seg: TrilobiteSegmenter, roi_img: np.ndarray, roi_body: np.ndarray, cfg: PipelineConfig):
    pred = seg._get_predictor()
    pred.set_image(roi_img)
    pos_points, neg_points = build_point_prompts_from_roi(roi_body, cfg.n_bg_points)
    cands = []
    for i, pp in enumerate(pos_points):
        point_coords = np.array([pp] + neg_points, dtype=np.float32)
        point_labels = np.array([1] + [0] * len(neg_points), dtype=np.int32)
        masks, scores, _ = pred.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        for j in range(masks.shape[0]):
            cands.append(
                {
                    "segmentation": masks[j].astype(bool),
                    "score": float(scores[j]),
                    "source": f"points_{i}_{j}",
                    "prompt_slot": i,
                }
            )
    return cands, pos_points, neg_points


def filter_candidates(cands, roi_body: np.ndarray, cfg: PipelineConfig):
    body_area = float(np.count_nonzero(roi_body))
    out = []
    for c in cands:
        m = c["segmentation"].astype(bool)
        area = float(np.count_nonzero(m))
        if area <= 0:
            continue
        inside = overlap_inside_ratio(m, roi_body)
        rel = area / (body_area + 1e-8)
        if inside < cfg.min_inside:
            continue
        if rel < cfg.min_rel_area or rel > cfg.max_rel_area:
            continue
        cc = dict(c)
        cc["inside_ratio"] = inside
        cc["rel_area"] = rel
        out.append(cc)
    return out


def add_consensus_score(cands, cfg: PipelineConfig):
    n = len(cands)
    if n == 0:
        return cands
    for c in cands:
        count = 0
        for o in cands:
            if mask_iou(c["segmentation"], o["segmentation"]) >= cfg.consensus_iou_thr:
                count += 1
        c["consensus"] = float(count)
        c["score_total"] = 0.45 * c.get("score", 0.0) + 0.35 * (count / max(1.0, n)) + 0.20 * c.get("inside_ratio", 0.0)
    return cands


def deduplicate_by_iou(cands, cfg: PipelineConfig):
    cands_sorted = sorted(cands, key=lambda x: x.get("score_total", x.get("score", 0.0)), reverse=True)
    kept = []
    for c in cands_sorted:
        keep = True
        for k in kept:
            if mask_iou(c["segmentation"], k["segmentation"]) >= cfg.dedup_iou_thr:
                keep = False
                break
        if keep:
            kept.append(c)
    return kept


def write_stage(stage_name: str, cands, base_img: np.ndarray, out_dir: Path, rows: list[dict[str, Any]]):
    stage_dir = out_dir / stage_name
    masks_dir = stage_dir / "masks"
    overlays_dir = stage_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    cands_sorted = sorted(cands, key=lambda a: float(a.get("score_total", a.get("score", 0.0))), reverse=True)
    for idx, ann in enumerate(cands_sorted):
        mask = ann["segmentation"].astype(bool)
        mask_id = f"{stage_name}_m{idx:04d}"
        mask_png = masks_dir / f"{mask_id}.png"
        overlay_png = overlays_dir / f"{mask_id}.png"
        cv2.imwrite(str(mask_png), mask_to_uint8(mask))
        overlay_rgb = make_overlay(base_img, mask, alpha=0.45)
        cv2.imwrite(str(overlay_png), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
        rows.append(
            {
                "stage": stage_name,
                "mask_id": mask_id,
                "rank_area_desc": idx,
                "area": int(np.count_nonzero(mask)),
                "score": safe_float(ann.get("score")),
                "score_total": safe_float(ann.get("score_total")),
                "consensus": safe_float(ann.get("consensus")),
                "inside_ratio": safe_float(ann.get("inside_ratio")),
                "rel_area": safe_float(ann.get("rel_area")),
                "source": str(ann.get("source", "")),
                "prompt_slot": ann.get("prompt_slot", ""),
                "predicted_iou": safe_float(ann.get("predicted_iou")),
                "stability_score": safe_float(ann.get("stability_score")),
                "bbox_xywh": safe_bbox(ann.get("bbox_xywh")),
                "mask_path": str(mask_png),
                "overlay_path": str(overlay_png),
            }
        )


def export_masks_raw(image_path: Path, checkpoint: str, out_dir: Path, cfg: PipelineConfig, device=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = TrilobiteSegmenter(checkpoint_path=checkpoint, device=device)
    anns = seg.generar_mascaras_automaticas(
        str(image_path),
        points_per_side=cfg.points_per_side,
        pred_iou_thresh=cfg.pred_iou_thresh,
        stability_score_thresh=cfg.stability_score_thresh,
        min_mask_region_area=cfg.min_mask_region_area,
    )
    if anns is None:
        raise RuntimeError("SAM devolvio None al generar mascaras.")
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    cands = []
    for a in anns:
        cands.append(
            {
                "segmentation": a["segmentation"].astype(bool),
                "score": safe_float(a.get("predicted_iou")),
                "source": "raw_auto",
                "predicted_iou": safe_float(a.get("predicted_iou")),
                "stability_score": safe_float(a.get("stability_score")),
                "bbox_xywh": safe_bbox(a.get("bbox")),
            }
        )
    rows = []
    write_stage("raw_auto", cands, image_rgb, out_dir, rows)
    cv2.imwrite(str(out_dir / "original.png"), image_bgr)
    df = pd.DataFrame(rows)
    csv_path = out_dir / "masks_metadata.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def export_masks_pipeline(image_path: Path, checkpoint: str, out_dir: Path, cfg: PipelineConfig, device=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = TrilobiteSegmenter(checkpoint_path=checkpoint, device=device)

    img, masks, box, scores = seg.segmentar_por_caja(str(image_path))
    best_mask, _ = seg.seleccionar_mejor_mascara_ponderada(masks, scores, box)
    body_mask = clean_body_mask(best_mask.astype(bool))
    bbox = bbox_from_mask(body_mask, margin=cfg.roi_margin)
    roi_img, roi_body = crop_by_bbox(img, body_mask, bbox)

    c_auto = candidates_auto(seg, roi_img, cfg)
    c_pts, pos_points, neg_points = candidates_points(seg, roi_img, roi_body, cfg)
    pool = c_auto + c_pts
    filtered = filter_candidates(pool, roi_body, cfg)
    filtered = add_consensus_score(filtered, cfg)
    final = deduplicate_by_iou(filtered, cfg)

    rows = []
    write_stage("auto", c_auto, roi_img, out_dir, rows)
    write_stage("points", c_pts, roi_img, out_dir, rows)
    write_stage("filtered", filtered, roi_img, out_dir, rows)
    write_stage("final", final, roi_img, out_dir, rows)

    # Guardar referencias de ROI y prompts para inspeccion.
    cv2.imwrite(str(out_dir / "roi_image.png"), cv2.cvtColor(roi_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "roi_body_mask.png"), mask_to_uint8(roi_body))
    prompt_rows = []
    for i, p in enumerate(pos_points):
        prompt_rows.append({"kind": "positive", "idx": i, "x": p[0], "y": p[1]})
    for i, p in enumerate(neg_points):
        prompt_rows.append({"kind": "negative", "idx": i, "x": p[0], "y": p[1]})
    pd.DataFrame(prompt_rows).to_csv(out_dir / "prompts_points.csv", index=False)

    df = pd.DataFrame(rows)
    csv_path = out_dir / "masks_metadata.csv"
    df.to_csv(csv_path, index=False)

    meta = {
        "image_path": str(image_path),
        "bbox_xyxy": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
        "n_auto": len(c_auto),
        "n_points": len(c_pts),
        "n_filtered": len(filtered),
        "n_final": len(final),
    }
    pd.DataFrame([meta]).to_csv(out_dir / "run_summary.csv", index=False)
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exporta mascaras SAM (modo raw o modo pipeline con ROI+prompts+filtros)."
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
    p.add_argument(
        "--mode",
        choices=["raw", "pipeline"],
        default="pipeline",
        help="raw: SAM automatico global. pipeline: ROI + puntos +/- + filtros del notebook.",
    )
    p.add_argument("--device", default=None, help="Dispositivo: cpu, cuda o mps. Por defecto autodetecta.")
    p.add_argument("--roi-margin", type=int, default=35)
    p.add_argument("--min-inside", type=float, default=0.92)
    p.add_argument("--min-rel-area", type=float, default=0.015)
    p.add_argument("--max-rel-area", type=float, default=0.80)
    p.add_argument("--consensus-iou-thr", type=float, default=0.60)
    p.add_argument("--dedup-iou-thr", type=float, default=0.75)
    p.add_argument("--n-bg-points", type=int, default=2)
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

    cfg = PipelineConfig(
        roi_margin=args.roi_margin,
        min_inside=args.min_inside,
        min_rel_area=args.min_rel_area,
        max_rel_area=args.max_rel_area,
        consensus_iou_thr=args.consensus_iou_thr,
        dedup_iou_thr=args.dedup_iou_thr,
        n_bg_points=args.n_bg_points,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area,
    )

    if args.mode == "raw":
        csv_path = export_masks_raw(image_path=image_path, checkpoint=args.checkpoint, out_dir=out_dir, cfg=cfg, device=args.device)
    else:
        csv_path = export_masks_pipeline(image_path=image_path, checkpoint=args.checkpoint, out_dir=out_dir, cfg=cfg, device=args.device)

    print(f"Export completado en: {out_dir}")
    print(f"Metadatos: {csv_path}")
    if args.mode == "pipeline":
        print("Etapas exportadas: auto, points, filtered, final (+ prompts_points.csv y run_summary.csv).")
    print("Columnas clave: stage, mask_id, area, score, score_total, source, inside_ratio, rel_area.")


if __name__ == "__main__":
    main()
