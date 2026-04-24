"""Inferencia heurística de etiquetas anatómicas a partir de máscaras binarias."""

from typing import Optional

import numpy as np

from src.segmentacion.seg_partes.auto_partes import compute_pca_axes


def _to_mask_bool(mask: np.ndarray) -> np.ndarray:
	"""Normaliza una máscara a binaria booleana."""
	if mask is None:
		return np.zeros((0, 0), dtype=bool)
	arr = np.asarray(mask)
	if arr.dtype == bool:
		return arr
	return arr > 127


def inferir_etiqueta_por_mascara(
	mask_result: np.ndarray,
	mask_trilobite: np.ndarray,
) -> Optional[str]:
	"""Infiere la etiqueta anatómica aplicando reglas geométricas de v3.

	Criterios (adaptados de select_cephalon_candidate, select_torso_candidate,
	select_axial_candidate_v3 y select_pleural_candidate del notebook v3):

	- Cefalón:      posición anterior, forma semicircular (ancho > largo en eje PCA),
					área ~12% del cuerpo, toca borde.
	- Tórax:        posición central (~pos_long 0.58), área grande (~35%), toca borde.
	- Pigidio:      posición posterior (pos_long > 0.60), área pequeña (~5%),
					forma semicircular.
	- Lóbulo axial: muy elongado en eje longitudinal (slender > 1.2), centrado
					lateralmente, pos_long 0.18–0.92.
	- Pleural izq./der.: lateral (perp_proj > 0 / < 0), forma vertical, toca
					borde, rel_area > 3.5%, pos_long 0.18–0.92.

	Devuelve un string con el label, o None si no se puede inferir.
	"""
	body_bool = _to_mask_bool(mask_trilobite)
	res_bool = _to_mask_bool(mask_result)

	if body_bool.size == 0 or res_bool.size == 0:
		return None
	if body_bool.shape != res_bool.shape:
		return None
	if not body_bool.any() or not res_bool.any():
		return None

	try:
		# ── 0) Restricción al cuerpo del trilobite ──────────────────────────
		# Solo analizar la parte de la máscara que cae dentro del cuerpo.
		# Esto evita que regiones externas distorsionen las métricas geométricas
		# y que zonas fuera del trilobite reciban etiquetas anatómicas incorrectas.
		intersect_bool = res_bool & body_bool
		mask_area_total = float(res_bool.sum())
		containment = float(intersect_bool.sum()) / (mask_area_total + 1e-8)

		# Si menos del 30% de la máscara está dentro del cuerpo → no es una parte
		if containment < 0.30 or intersect_bool.sum() < 50:
			return None

		# A partir de aquí trabajar solo con la intersección
		res_bool = intersect_bool

		# ── 1) Eje PCA del cuerpo ───────────────────────────────────────────
		# compute_pca_axes orienta axis (cefalón en pmin), pero no fija perp.
		# Lo orientamos hacia la derecha para mantener izq/der consistentes.
		center, axis, perp_raw = compute_pca_axes(body_bool)
		perp = perp_raw.copy()
		if perp[0] < 0:
			perp = -perp

		ys_b, xs_b = np.where(body_bool)
		coords_b = np.column_stack([xs_b, ys_b]).astype(float)
		proj_b = (coords_b - center) @ axis
		pmin, pmax = float(proj_b.min()), float(proj_b.max())
		p_range = pmax - pmin + 1e-8

		# ── 2) Geometría de la máscara candidata ────────────────────────────
		ys_r, xs_r = np.where(res_bool)
		coords_r = np.column_stack([xs_r, ys_r]).astype(float)
		ctr = coords_r.mean(axis=0)

		# Posición longitudinal del centroide [0=cefalón, 1=pigidio]
		pos_long = float(np.clip(((ctr - center) @ axis - pmin) / p_range, 0.0, 1.0))

		# Proyección lateral del centroide (negativo=der, positivo=izq)
		perp_proj = float((ctr - center) @ perp)

		# Elongación en el eje corporal
		proj_along = (coords_r - center) @ axis
		proj_perp_r = (coords_r - center) @ perp
		std_along = float(np.std(proj_along)) + 1e-6
		std_perp = float(np.std(proj_perp_r)) + 1e-6
		slender = std_along / std_perp

		extent_along = float(proj_along.max() - proj_along.min()) + 1e-6
		extent_perp = float(proj_perp_r.max() - proj_perp_r.min())
		width_ratio = extent_perp / extent_along  # >1 -> más ancho que largo

		# Área relativa al cuerpo
		body_area = float(body_bool.sum())
		mask_area = float(res_bool.sum())
		rel_area = mask_area / (body_area + 1e-8)

		# Contacto con el borde del cuerpo (erosión 4-conexa sin cv2)
		h, w = body_bool.shape
		pad = np.pad(body_bool, 1, constant_values=False)
		border = np.zeros_like(body_bool, dtype=bool)
		for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
			border |= ~pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
		body_border = body_bool & border
		edge_touch = float((res_bool & body_border).sum()) / (mask_area + 1e-8)

		# Caja envolvente (para verticality en pleurales)
		mask_w = int(xs_r.max() - xs_r.min() + 1)
		mask_h = int(ys_r.max() - ys_r.min() + 1)

		# Fracción del ancho transversal del cuerpo cubierto por la máscara [0, 1]
		# Diferencia clave tórax (ancho) vs axial (estrecho)
		proj_body_perp_full = (coords_b - center) @ perp
		body_perp_range = float(proj_body_perp_full.max() - proj_body_perp_full.min()) + 1e-8
		mask_width_frac = (proj_perp_r.max() - proj_perp_r.min()) / body_perp_range

		# ── 3) Lateralidad normalizada ──────────────────────────────────────
		# 0 = centro exacto, 1 = borde exterior del cuerpo
		proj_body_perp = (coords_b - center) @ perp
		body_perp_half = max(float(proj_body_perp.max()), abs(float(proj_body_perp.min()))) + 1e-8
		lateral_norm = abs(perp_proj) / body_perp_half

		# ── 4) Scoring por etiqueta ─────────────────────────────────────────
		# score_total de SAM sustituido por NEUTRAL=0.7 (rango típico 0.7–0.95)
		neutral = 0.7
		scores: dict[str, float] = {}

		# --- Cefalón ---
		# Filtros: anterior (pos_long <= 0.70) y área mínima
		if pos_long <= 0.70 and rel_area >= 0.015:
			ant_bonus = float(np.clip(1.0 - pos_long / 0.62, 0.0, 1.0))
			area_bonus = max(0.0, 1.0 - abs(rel_area - 0.12) / 0.18)
			edge_bonus = float(np.clip(edge_touch / 0.12, 0.0, 1.0))
			width_bonus = float(np.clip((width_ratio - 0.8) / 1.2, 0.0, 1.0))
			sc = (
				0.40 * neutral
				+ 0.25 * ant_bonus
				+ 0.20 * width_bonus
				+ 0.10 * edge_bonus
				+ 0.05 * area_bonus
			)
			if sc >= 0.30:
				scores["Cefalón"] = float(np.clip(sc, 0.0, 1.0))

		# --- Tórax ---
		# Esperamos tórax céntrico, relativamente ancho y no excesivamente fino
		if lateral_norm <= 0.40 and mask_width_frac >= 0.28:
			band_t = max(0.0, 1.0 - abs(pos_long - 0.58) / 0.33)
			area_bonus_t = max(0.0, 1.0 - abs(rel_area - 0.35) / 0.35)
			edge_clip_t = float(np.clip(edge_touch / 0.12, 0.0, 1.0))
			center_bonus_t = float(np.clip(1.0 - lateral_norm / 0.35, 0.0, 1.0))
			width_bonus_t = float(np.clip((mask_width_frac - 0.35) / 0.45, 0.0, 1.0))
			stout_bonus_t = float(np.clip((2.6 - slender) / 1.8, 0.0, 1.0))
			sc_torax = (
				0.34 * neutral
				+ 0.16 * band_t
				+ 0.16 * area_bonus_t
				+ 0.12 * edge_clip_t
				+ 0.10 * center_bonus_t
				+ 0.08 * width_bonus_t
				+ 0.04 * stout_bonus_t
			)
			scores["Tórax"] = float(np.clip(sc_torax, 0.0, 1.0))

		# --- Pigidio ---
		# Simétrico al cefalón, pero en la zona posterior
		if pos_long >= 0.30 and rel_area >= 0.005:
			post_bonus = float(np.clip((pos_long - 0.60) / 0.32, 0.0, 1.0))
			area_bonus_p = max(0.0, 1.0 - abs(rel_area - 0.05) / 0.10)
			width_bonus_p = float(np.clip((width_ratio - 0.8) / 1.2, 0.0, 1.0))
			edge_bonus_p = float(np.clip(edge_touch / 0.12, 0.0, 1.0))
			sc_pig = (
				0.40 * neutral
				+ 0.25 * post_bonus
				+ 0.20 * width_bonus_p
				+ 0.10 * edge_bonus_p
				+ 0.05 * area_bonus_p
			)
			scores["Pigidio"] = float(np.clip(sc_pig, 0.0, 1.0))

		# --- Lóbulo axial ---
		# Más estrecho y alargado longitudinalmente que el tórax
		if 0.18 <= pos_long <= 0.92 and lateral_norm <= 0.38:
			shape_bonus = float(np.clip((slender - 1.2) / 3.0, 0.0, 1.0))
			lateral_px = abs((ctr[0] - center[0]) / (float(w) + 1e-8))
			center_bonus = float(np.clip(1.0 - lateral_px / 0.20, 0.0, 1.0))
			narrow_bonus_ax = float(np.clip((0.55 - mask_width_frac) / 0.35, 0.0, 1.0))
			sc_axial = (
				0.34 * neutral
				+ 0.28 * center_bonus
				+ 0.24 * shape_bonus
				+ 0.14 * narrow_bonus_ax
			)
			scores["Lóbulo axial"] = float(np.clip(sc_axial, 0.0, 1.0))

		# --- Pleurales ---
		# Regiones laterales, más finas e irregulares
		if rel_area >= 0.020 and 0.15 <= pos_long <= 0.95 and lateral_norm >= 0.14:
			verticality = float(np.clip((mask_h / (mask_w + 1e-8) - 0.9) / 2.2, 0.0, 1.0))
			edge_bonus_pl = float(np.clip(edge_touch / 0.20, 0.0, 1.0))
			lateral_bonus = float(np.clip((lateral_norm - 0.18) / 0.45, 0.0, 1.0))
			narrow_bonus = float(np.clip((0.62 - mask_width_frac) / 0.42, 0.0, 1.0))
			sc_pl = float(
				np.clip(
					0.30 * neutral
					+ 0.20 * verticality
					+ 0.16 * edge_bonus_pl
					+ 0.24 * lateral_bonus
					+ 0.10 * narrow_bonus,
					0.0,
					1.0,
				)
			)
			if perp_proj < 0:
				scores["Pleural der."] = sc_pl
			else:
				scores["Pleural izq."] = sc_pl

		if not scores:
			return None

		ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
		best_label, best_score = ordered[0]
		second_score = ordered[1][1] if len(ordered) > 1 else 0.0
		margin = best_score - second_score

		# Filtro de confianza base
		min_confidence = 0.53
		min_margin = 0.04
		# Para pleurales relajamos umbral por mayor irregularidad geométrica
		if best_label in {"Pleural izq.", "Pleural der."}:
			min_confidence = 0.44
			min_margin = 0.01
		if best_score < min_confidence:
			return None
		if margin < min_margin:
			return None

		return best_label
	except Exception:
		return None
