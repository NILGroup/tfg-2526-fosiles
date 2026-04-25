"""Carga etiquetas de Label Studio para evaluacion de segmentacion por partes."""

from __future__ import annotations

import glob
import json
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import unquote

import cv2
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CANONICAL_CLASS_DISPLAY = {
    "trilobite": "Trilobite",
    "cefalon": "Cefalon",
    "torax": "Torax",
    "pigidio": "Pigidio",
    "lobulo_axial": "Lobulo axial",
    "lobulo_pleural_derecho": "Lobulo pleural derecho",
    "lobulo_pleural_izquierdo": "Lobulo pleural izquierdo",
}
CANONICAL_CLASS_KEYS = list(CANONICAL_CLASS_DISPLAY.keys())

_CLASS_ALIASES = {
    "trilobite": "trilobite",
    "cefalon": "cefalon",
    "torax": "torax",
    "pigidio": "pigidio",
    "lobulo axial": "lobulo_axial",
    "lobulo pleural derecho": "lobulo_pleural_derecho",
    "lobulo pleural izquierdo": "lobulo_pleural_izquierdo",
}


@dataclass
class SegmentationSample:
    """Representa una imagen anotada con sus mascaras GT por clase."""

    image_id: int
    image_ls_path: str
    especie: str
    nombre_archivo: str
    ruta_imagen_rel: str
    ruta_imagen_abs: str
    gt_masks: Dict[str, np.ndarray]


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _normalize_text(text: str) -> str:
    value = _strip_accents(str(text)).lower().strip()
    value = " ".join(value.split())
    return value


def _normalize_label_class(raw_label: str) -> Optional[str]:
    key = _normalize_text(raw_label)
    return _CLASS_ALIASES.get(key)


def _normalize_ls_filename(filename: str) -> str:
    out = filename
    for ch in ["[", "]", "@"]:
        out = out.replace(ch, "")
    return out


def _to_data_relative_path(ruta_completa: str) -> str:
    path_norm = ruta_completa.replace("\\", "/")
    if "/data/" in path_norm:
        tail = path_norm.split("/data/", 1)[1]
        return os.path.join("data", tail).replace("\\", "/")

    parts = Path(path_norm).parts
    if "data" in parts:
        idx = parts.index("data")
        return str(Path(*parts[idx:])).replace("\\", "/")

    return path_norm


def _parse_label_studio_name(image_field: str) -> Tuple[Optional[str], str]:
    """Extrae (especie, nombre_archivo) de /data/upload/.../hash-especie-nombre.jpg."""
    base_name = unquote(os.path.basename(image_field))

    if "-" in base_name:
        tail = base_name.split("-", 1)[1]
    else:
        tail = base_name

    if "-" not in tail:
        return None, _normalize_ls_filename(tail)

    especie, original_name = tail.split("-", 1)
    return _normalize_text(especie), _normalize_ls_filename(original_name)


def _polygon_to_mask(points_pct: List[List[float]], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if not points_pct:
        return mask

    points_px = []
    for x_pct, y_pct in points_pct:
        px_x = int((float(x_pct) / 100.0) * width)
        px_y = int((float(y_pct) / 100.0) * height)
        points_px.append([px_x, px_y])

    pts = np.array(points_px, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], color=1)
    return mask


class LabelStudioSegmentationLoader:
    """Convierte exportaciones Label Studio en muestras GT por clase anatomica."""

    def __init__(self, labels_dir: str, metadata_csv: str):
        self.labels_dir = labels_dir
        self.metadata_csv = metadata_csv
        self.image_map, self.fallback_map = self._build_image_map()

    def _build_image_map(self) -> Tuple[Dict[Tuple[str, str], str], Dict[str, str]]:
        df = pd.read_csv(self.metadata_csv)

        required = {"especie", "nombre_archivo", "ruta_completa"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Faltan columnas en CSV: {sorted(missing)}")

        image_map: Dict[Tuple[str, str], str] = {}
        fallback_map: Dict[str, str] = {}

        for _, row in df.iterrows():
            especie = _normalize_text(row["especie"])
            name = _normalize_text(_normalize_ls_filename(str(row["nombre_archivo"])))
            ruta_rel = _to_data_relative_path(str(row["ruta_completa"]))

            image_map[(especie, name)] = ruta_rel

            # Fallback por nombre si no hay colisiones.
            if name in fallback_map and fallback_map[name] != ruta_rel:
                fallback_map[name] = ""
            else:
                fallback_map[name] = ruta_rel

        fallback_map = {k: v for k, v in fallback_map.items() if v}
        return image_map, fallback_map

    def _resolve_image_path(self, especie: str, nombre_archivo: str) -> Optional[str]:
        key = (_normalize_text(especie), _normalize_text(nombre_archivo))
        ruta_rel = self.image_map.get(key)
        if ruta_rel:
            return ruta_rel

        # Fallback por nombre unicamente si es unico.
        return self.fallback_map.get(_normalize_text(nombre_archivo))

    def load(self) -> List[SegmentationSample]:
        pattern = os.path.join(self.labels_dir, "*.json")
        json_files = sorted(glob.glob(pattern))

        samples: List[SegmentationSample] = []
        for json_path in json_files:
            with open(json_path, "r", encoding="utf-8") as f:
                items = json.load(f)

            items = items if isinstance(items, list) else [items]
            for item in items:
                image_ls_path = str(item.get("image", ""))
                especie, nombre_archivo = _parse_label_studio_name(image_ls_path)

                if not especie:
                    continue

                ruta_rel = self._resolve_image_path(especie, nombre_archivo)
                if not ruta_rel:
                    continue

                ruta_abs = str((PROJECT_ROOT / ruta_rel).resolve())
                labels = item.get("label", []) or []

                width = None
                height = None
                for ann in labels:
                    width = ann.get("original_width")
                    height = ann.get("original_height")
                    if width and height:
                        break

                if not width or not height:
                    img = cv2.imread(ruta_abs)
                    if img is None:
                        continue
                    height, width = img.shape[:2]

                gt_masks = {
                    class_key: np.zeros((int(height), int(width)), dtype=np.uint8)
                    for class_key in CANONICAL_CLASS_KEYS
                }

                for ann in labels:
                    polygonlabels = ann.get("polygonlabels") or []
                    if not polygonlabels:
                        continue

                    class_key = _normalize_label_class(polygonlabels[0])
                    if not class_key:
                        continue

                    points_pct = ann.get("points") or []
                    poly_mask = _polygon_to_mask(points_pct, int(width), int(height))
                    gt_masks[class_key] = np.maximum(gt_masks[class_key], poly_mask)

                samples.append(
                    SegmentationSample(
                        image_id=int(item.get("id", -1)),
                        image_ls_path=image_ls_path,
                        especie=especie,
                        nombre_archivo=nombre_archivo,
                        ruta_imagen_rel=ruta_rel,
                        ruta_imagen_abs=ruta_abs,
                        gt_masks=gt_masks,
                    )
                )

        return samples
