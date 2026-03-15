from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.deteccion_regla.regla import DetectorRegla
from src.deteccion_regla.puntos import AnalizadorRegla
from src.segmentacion.trilo_segment import TrilobiteSegmenter
from .image_utils import overlay_mask


@dataclass
class PipelineConfig:
    roi_margin: int = 35
    min_inside: float = 0.92
    min_rel_area: float = 0.015
    max_rel_area: float = 0.80
    consensus_iou_thr: float = 0.60
    dedup_iou_thr: float = 0.95
    n_bg_points: int = 2
    points_per_side: int = 24
    pred_iou_thresh: float = 0.80
    stability_score_thresh: float = 0.88
    min_mask_region_area: int = 120


# def _clean_body_mask(mask_bool: np.ndarray) -> np.ndarray:
#     mask_u8 = (mask_bool.astype(np.uint8)) * 255
#     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
#     cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
#     cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
#     n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
#     if n_comp <= 1:
#         return cleaned > 0
#     biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
#     return labels == biggest


# def _bbox_from_mask(mask_bool: np.ndarray, margin: int) -> Tuple[int, int, int, int]:
#     ys, xs = np.where(mask_bool)
#     if xs.size == 0:
#         raise ValueError("Mascara vacia")
#     y1, y2 = int(ys.min()), int(ys.max())
#     x1, x2 = int(xs.min()), int(xs.max())
#     h, w = mask_bool.shape
#     x1 = max(0, x1 - margin)
#     y1 = max(0, y1 - margin)
#     x2 = min(w - 1, x2 + margin)
#     y2 = min(h - 1, y2 + margin)
#     return x1, y1, x2, y2


# def _crop_by_bbox(
#     image_rgb: np.ndarray, mask_bool: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]
# ) -> Tuple[np.ndarray, np.ndarray]:
#     x1, y1, x2, y2 = bbox_xyxy
#     return image_rgb[y1 : y2 + 1, x1 : x2 + 1], mask_bool[y1 : y2 + 1, x1 : x2 + 1]


# def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
#     inter = np.logical_and(a, b).sum()
#     union = np.logical_or(a, b).sum()
#     return 0.0 if union == 0 else float(inter / union)


# def _inside_ratio(candidate: np.ndarray, body_mask: np.ndarray) -> float:
#     inside = np.logical_and(candidate, body_mask).sum()
#     area = candidate.sum()
#     return 0.0 if area == 0 else float(inside / area)


# def _body_axis_projection(body_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
#     ys, xs = np.where(body_mask)
#     pts = np.column_stack([xs, ys]).astype(np.float64)
#     center = pts.mean(axis=0)
#     cov = np.cov(pts, rowvar=False)
#     eigvals, eigvecs = np.linalg.eigh(cov)
#     axis = eigvecs[:, int(np.argmax(eigvals))]
#     proj = (pts - center) @ axis
#     return axis, center, float(proj.min()), float(proj.max())


# def _build_point_prompts_from_roi(
#     roi_body: np.ndarray, n_bg_points: int = 2
# ) -> Tuple[List[List[float]], List[List[float]]]:
#     axis, center, pmin, pmax = _body_axis_projection(roi_body)
#     ys, xs = np.where(roi_body)
#     pts = np.column_stack([xs, ys]).astype(np.float64)
#     proj = (pts - center) @ axis
#     pos = (proj - pmin) / (pmax - pmin + 1e-8)

#     targets = [0.18, 0.55, 0.86]
#     pos_points: List[List[float]] = []
#     for target in targets:
#         idx = int(np.argmin(np.abs(pos - target)))
#         p = pts[idx]
#         pos_points.append([float(p[0]), float(p[1])])

#     h, w = roi_body.shape
#     bg_candidates = np.array(
#         [
#             [0.03 * w, 0.03 * h],
#             [0.97 * w, 0.03 * h],
#             [0.03 * w, 0.97 * h],
#             [0.97 * w, 0.97 * h],
#             [0.50 * w, 0.03 * h],
#             [0.50 * w, 0.97 * h],
#         ],
#         dtype=np.float64,
#     )
#     neg_points: List[List[float]] = []
#     for p in bg_candidates:
#         x, y = int(np.clip(p[0], 0, w - 1)), int(np.clip(p[1], 0, h - 1))
#         if not roi_body[y, x]:
#             neg_points.append([float(x), float(y)])
#         if len(neg_points) >= n_bg_points:
#             break

#     return pos_points, neg_points


# def _candidates_auto(
#     seg: TrilobiteSegmenter, roi_img: np.ndarray, cfg: PipelineConfig
# ) -> List[Dict[str, Any]]:
#     gen = seg._get_mask_generator(
#         points_per_side=cfg.points_per_side,
#         pred_iou_thresh=cfg.pred_iou_thresh,
#         stability_score_thresh=cfg.stability_score_thresh,
#         min_mask_region_area=cfg.min_mask_region_area,
#     )
#     anns = gen.generate(roi_img)
#     return [
#         {
#             "segmentation": a["segmentation"].astype(bool),
#             "score": float(a.get("predicted_iou", 0.0)),
#             "source": "auto",
#             "predicted_iou": float(a.get("predicted_iou", 0.0)),
#             "stability_score": float(a.get("stability_score", 0.0)),
#         }
#         for a in anns
#     ]


# def _candidates_points(
#     seg: TrilobiteSegmenter, roi_img: np.ndarray, roi_body: np.ndarray, cfg: PipelineConfig
# ) -> List[Dict[str, Any]]:
#     pred = seg._get_predictor()
#     pred.set_image(roi_img)
#     pos_points, neg_points = _build_point_prompts_from_roi(roi_body, cfg.n_bg_points)
#     cands: List[Dict[str, Any]] = []

#     for i, pp in enumerate(pos_points):
#         point_coords = np.array([pp] + neg_points, dtype=np.float32)
#         point_labels = np.array([1] + [0] * len(neg_points), dtype=np.int32)
#         masks, scores, _ = pred.predict(
#             point_coords=point_coords,
#             point_labels=point_labels,
#             multimask_output=True,
#         )
#         for j in range(masks.shape[0]):
#             cands.append(
#                 {
#                     "segmentation": masks[j].astype(bool),
#                     "score": float(scores[j]),
#                     "source": f"points_{i}_{j}",
#                     "prompt_slot": i,
#                 }
#             )

#     return cands


# def _filter_candidates(
#     cands: List[Dict[str, Any]], roi_body: np.ndarray, cfg: PipelineConfig
# ) -> List[Dict[str, Any]]:
#     body_area = float(np.count_nonzero(roi_body))
#     out: List[Dict[str, Any]] = []
#     for c in cands:
#         m = c["segmentation"].astype(bool)
#         area = float(np.count_nonzero(m))
#         if area <= 0:
#             continue
#         inside = _inside_ratio(m, roi_body)
#         rel = area / (body_area + 1e-8)
#         if inside < cfg.min_inside:
#             continue
#         if rel < cfg.min_rel_area or rel > cfg.max_rel_area:
#             continue

#         cc = dict(c)
#         cc["inside_ratio"] = inside
#         cc["rel_area"] = rel
#         out.append(cc)

#     return out


# def _add_consensus_score(
#     cands: List[Dict[str, Any]], cfg: PipelineConfig
# ) -> List[Dict[str, Any]]:
#     n_cands = len(cands)
#     if n_cands == 0:
#         return cands
#     for c in cands:
#         count = 0
#         for other in cands:
#             if _mask_iou(c["segmentation"], other["segmentation"]) >= cfg.consensus_iou_thr:
#                 count += 1
#         c["consensus"] = float(count)
#         c["score_total"] = (
#             0.45 * c.get("score", 0.0)
#             + 0.35 * (count / max(1.0, float(n_cands)))
#             + 0.20 * c.get("inside_ratio", 0.0)
#         )
#     return cands


# def _deduplicate_by_iou(
#     cands: List[Dict[str, Any]], cfg: PipelineConfig
# ) -> List[Dict[str, Any]]:
#     cands_sorted = sorted(
#         cands, key=lambda x: x.get("score_total", x.get("score", 0.0)), reverse=True
#     )
#     kept: List[Dict[str, Any]] = []
#     for c in cands_sorted:
#         keep = True
#         for k in kept:
#             if _mask_iou(c["segmentation"], k["segmentation"]) >= cfg.dedup_iou_thr:
#                 keep = False
#                 break
#         if keep:
#             kept.append(c)
#     return kept


# def _mask_bbox_xyxy(mask: np.ndarray) -> Tuple[int, int, int, int]:
#     ys, xs = np.where(mask)
#     if xs.size == 0:
#         raise ValueError("Mascara vacia")
#     return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


# def _mask_centroid(mask: np.ndarray) -> Optional[Tuple[float, float]]:
#     ys, xs = np.where(mask)
#     if xs.size == 0:
#         return None
#     return float(xs.mean()), float(ys.mean())


# def _normalize_points(points: List[Tuple[float, float]], w: int, h: int) -> List[List[float]]:
#     norm: List[List[float]] = []
#     for x, y in points:
#         x_clip = float(np.clip(x, 0, w - 1))
#         y_clip = float(np.clip(y, 0, h - 1))
#         norm.append([x_clip, y_clip])
#     return norm


class BackendServices:
    def __init__(self, model_path: str) -> None:
        """Inicialización de las clases de detección y segmentación con el modelo compartido."""
        self.detector = DetectorRegla(model_path)
        self.analizador = AnalizadorRegla()
        self.segmentador = TrilobiteSegmenter(shared_model=self.detector.get_model())
        #self.pipeline_cfg = PipelineConfig()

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

    def segmentar_con_punto(
        self, img: np.ndarray, x: float, y: float
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Segmenta usando un punto proporcionado por el usuario."""
        try:
            _, mask, _, _ = self.segmentador.segmentar_por_punto(img, point=(x, y))
            res_img = overlay_mask(img, mask, alpha=0.4)
            return res_img, None
        except Exception as e:
            return None, str(e)

    # def segmentar_mascaras_candidatas(
    #     self, img: np.ndarray, max_masks: int = 8
    # ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[np.ndarray], Optional[str]]:
    #     """Genera máscaras candidatas para edición human-in-the-loop."""

    #     max_masks = int(np.clip(max_masks, 1, 20))

    #     try:
    #         image, masks_pred, input_box, scores = self.segmentador.segmentar_por_caja(img) # NO VA A FUNCIONAR
    #         best_mask_pred, _ = self.segmentador.seleccionar_mejor_mascara_ponderada( # NO VA A FUNCIONAR
    #             masks_pred, scores, input_box
    #         )

    #         body_mask = _clean_body_mask(best_mask_pred.astype(bool))
    #         roi_bbox = _bbox_from_mask(body_mask, margin=self.pipeline_cfg.roi_margin)
    #         roi_img, roi_body = _crop_by_bbox(image, body_mask, roi_bbox)
    #         x1, y1, x2, y2 = roi_bbox
    #         roi_w = x2 - x1 + 1
    #         roi_h = y2 - y1 + 1

    #         c_box: List[Dict[str, Any]] = []
    #         for idx in range(masks_pred.shape[0]):
    #             full_mask = masks_pred[idx].astype(bool)
    #             roi_mask = full_mask[y1 : y2 + 1, x1 : x2 + 1]
    #             c_box.append(
    #                 {
    #                     "segmentation": roi_mask,
    #                     "score": float(scores[idx]),
    #                     "source": f"box_{idx}",
    #                 }
    #             )

    #         # Para modo interactivo priorizamos respuesta rápida:
    #         # empezamos con candidatas por caja y añadimos prompts automáticos
    #         # solo cuando el usuario pide más de 3 máscaras.
    #         pool = list(c_box)
    #         if max_masks > len(pool):
    #             try:
    #                 c_points = _candidates_points(
    #                     self.segmentador, roi_img, roi_body, self.pipeline_cfg
    #                 )
    #                 pool.extend(c_points)
    #             except Exception:
    #                 # Si falla el refuerzo por puntos, continuamos con las de caja.
    #                 pass

    #         if not pool:
    #             # Fallback final: usar la máscara global principal.
    #             pool = [
    #                 {
    #                     "segmentation": best_mask_pred[y1 : y2 + 1, x1 : x2 + 1].astype(bool),
    #                     "score": 0.0,
    #                     "source": "best_global",
    #                 }
    #             ]

    #         filtered = _filter_candidates(pool, roi_body, self.pipeline_cfg)
    #         if not filtered:
    #             filtered = pool
    #         filtered = _add_consensus_score(filtered, self.pipeline_cfg)
    #         final = _deduplicate_by_iou(filtered, self.pipeline_cfg)
    #         ranked = final if final else filtered
    #         ranked = sorted(
    #             ranked, key=lambda x: x.get("score_total", x.get("score", 0.0)), reverse=True
    #         )

    #         # Garantiza variedad mínima para que el slider tenga efecto:
    #         # si la deduplicación elimina casi todo, recuperamos candidatas
    #         # del ranking filtrado para completar hasta el máximo pedido.
    #         target_count = min(max_masks, len(filtered))
    #         if len(ranked) < target_count:
    #             fallback_sorted = sorted(
    #                 filtered,
    #                 key=lambda x: x.get("score_total", x.get("score", 0.0)),
    #                 reverse=True,
    #             )
    #             used_keys = {
    #                 (
    #                     str(c.get("source", "")),
    #                     int(np.count_nonzero(c["segmentation"])),
    #                     round(float(c.get("score", 0.0)), 6),
    #                 )
    #                 for c in ranked
    #             }
    #             for cand in fallback_sorted:
    #                 key = (
    #                     str(cand.get("source", "")),
    #                     int(np.count_nonzero(cand["segmentation"])),
    #                     round(float(cand.get("score", 0.0)), 6),
    #                 )
    #                 if key in used_keys:
    #                     continue
    #                 ranked.append(cand)
    #                 used_keys.add(key)
    #                 if len(ranked) >= target_count:
    #                     break

    #         h_img, w_img = image.shape[:2]
    #         salida: List[Dict[str, Any]] = []

    #         for idx, cand in enumerate(ranked[:max_masks], start=1):
    #             roi_mask = cand["segmentation"].astype(bool)
    #             if roi_mask.shape != (roi_h, roi_w):
    #                 roi_mask = (
    #                     cv2.resize(
    #                         roi_mask.astype(np.uint8),
    #                         (roi_w, roi_h),
    #                         interpolation=cv2.INTER_NEAREST,
    #                     )
    #                     > 0
    #                 )

    #             full_mask = np.zeros((h_img, w_img), dtype=bool)
    #             full_mask[y1 : y2 + 1, x1 : x2 + 1] = roi_mask

    #             area = int(np.count_nonzero(full_mask))
    #             if area == 0:
    #                 continue

    #             bx1, by1, bx2, by2 = _mask_bbox_xyxy(full_mask)
    #             salida.append(
    #                 {
    #                     "id": f"mask_{idx:02d}",
    #                     "etiqueta": f"Máscara {idx}",
    #                     "score": float(cand.get("score_total", cand.get("score", 0.0))),
    #                     "area_px": area,
    #                     "bbox_xyxy": {
    #                         "x_min": bx1,
    #                         "y_min": by1,
    #                         "x_max": bx2,
    #                         "y_max": by2,
    #                     },
    #                     "source": str(cand.get("source", "candidate")),
    #                     "mask": full_mask,
    #                 }
    #             )

    #         if not salida:
    #             return None, None, "No se pudieron convertir máscaras candidatas"

    #         preview = overlay_mask(image, salida[0]["mask"], alpha=0.40)
    #         return salida, preview, None
    #     except Exception as exc:
    #         return None, None, str(exc)

    # def refinar_mascara_con_prompts(
    #     self,
    #     img: np.ndarray,
    #     selected_mask: np.ndarray,
    #     positivos: List[Tuple[float, float]],
    #     negativos: List[Tuple[float, float]],
    # ) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray], Optional[str]]:
    #     """Refina una máscara a partir de puntos positivos/negativos del usuario."""
    #     h_img, w_img = img.shape[:2]
    #     mask_seed = selected_mask.astype(bool)
    #     if mask_seed.shape != (h_img, w_img):
    #         return None, None, "La máscara seleccionada no coincide con el tamaño de la imagen"
    #     if not np.any(mask_seed):
    #         return None, None, "La máscara seleccionada está vacía"

    #     pos_norm = _normalize_points(positivos, w_img, h_img)
    #     neg_norm = _normalize_points(negativos, w_img, h_img)
    #     if not pos_norm and not neg_norm:
    #         return None, None, "Debes añadir al menos un prompt positivo o negativo"

    #     point_coords: List[List[float]] = []
    #     point_labels: List[int] = []
    #     for p in pos_norm:
    #         point_coords.append(p)
    #         point_labels.append(1)
    #     for p in neg_norm:
    #         point_coords.append(p)
    #         point_labels.append(0)

    #     centroid = _mask_centroid(mask_seed)
    #     if centroid is not None:
    #         point_coords.append([centroid[0], centroid[1]])
    #         point_labels.append(1)

    #     box_prompt = None
    #     try:
    #         bx1, by1, bx2, by2 = _mask_bbox_xyxy(mask_seed)
    #         box_prompt = np.array([bx1, by1, bx2, by2], dtype=np.float32)
    #     except ValueError:
    #         box_prompt = None

    #     try:
    #         predictor = self.segmentador._get_predictor()
    #         predictor.set_image(img)
    #         masks, scores, _ = predictor.predict(
    #             point_coords=np.asarray(point_coords, dtype=np.float32),
    #             point_labels=np.asarray(point_labels, dtype=np.int32),
    #             box=box_prompt,
    #             multimask_output=True,
    #         )
    #     except Exception as exc:
    #         return None, None, str(exc)

    #     if masks is None or masks.size == 0:
    #         return None, None, "No se pudo refinar la máscara con los prompts dados"

    #     best_idx = 0
    #     best_metric = -1.0
    #     for idx in range(masks.shape[0]):
    #         cand = masks[idx].astype(bool)
    #         if not np.any(cand):
    #             continue
    #         iou = _mask_iou(cand, mask_seed)
    #         metric = 0.65 * iou + 0.35 * float(scores[idx])
    #         if metric > best_metric:
    #             best_metric = metric
    #             best_idx = idx

    #     refined_mask = masks[best_idx].astype(bool)
    #     if not np.any(refined_mask):
    #         refined_mask = mask_seed.copy()

    #     try:
    #         bx1, by1, bx2, by2 = _mask_bbox_xyxy(refined_mask)
    #     except ValueError:
    #         return None, None, "La máscara refinada quedó vacía"

    #     mask_info: Dict[str, Any] = {
    #         "score": float(scores[best_idx]),
    #         "area_px": int(np.count_nonzero(refined_mask)),
    #         "bbox_xyxy": {
    #             "x_min": bx1,
    #             "y_min": by1,
    #             "x_max": bx2,
    #             "y_max": by2,
    #         },
    #         "mask": refined_mask,
    #     }
    #     preview = overlay_mask(img, refined_mask, alpha=0.40)
    #     return mask_info, preview, None
