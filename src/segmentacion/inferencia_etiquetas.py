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

	- Cefalón:      	posición anterior, forma semicircular (ancho > largo en eje PCA),
						área grande del cuerpo, toca borde.
	- Tórax:        	posición central, área grande, toca borde.
	- Pigidio:      	posición posterior (pos_long > 0.60), área pequeña,
						forma semicircular.
	- Glabela:      	región interna del cefalón (anterior), pequeña,
						no toca borde exterior, forma compacta (similar ancho/largo,
						o ligeramente más larga).
	- Lóbulo axial: 	muy elongado en eje longitudinal, centrado
						lateralmente.
	- Lóbulos pleurales: lateral (perp_proj > 0 / < 0), forma vertical,
					 	toca borde.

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
		# Este bloque define “dónde está delante/detrás e izquierda/derecha” en la imagen

		# Se calculan los ejes principales del cuerpo del trilobites
		# center: centro del cuerpo, axis: eje longitudinal (de cefalón a pigidio), perp_raw: eje transversal
		center, axis, perp_raw = compute_pca_axes(body_bool)

		# El eje transversal se orienta hacia la derecha del cuerpo (perp positivo a la derecha, negativo a la izquierda)
		perp = perp_raw.copy()
		if perp[0] < 0:
			perp = -perp

		ys_b, xs_b = np.where(body_bool)
		coords_b = np.column_stack([xs_b, ys_b]).astype(float) # coordenadas (x,y) de píxeles del cuerpo
		proj_b = (coords_b - center) @ axis # proyección sobre axis para cada píxel del cuerpo
		pmin, pmax = float(proj_b.min()), float(proj_b.max()) # proyección mínima y máxima del cuerpo en el eje longitudinal
		p_range = pmax - pmin + 1e-8 # longitud total del cuerpo en el eje longitudinal

		# ── 2) Geometría de la máscara candidata ────────────────────────────
		ys_r, xs_r = np.where(res_bool)
		coords_r = np.column_stack([xs_r, ys_r]).astype(float) # coordenadas (x,y) de píxeles de la máscara candidata
		ctr = coords_r.mean(axis=0) # centroide de la máscara candidata

		# Posición longitudinal del centroide [0=cefalón, 1=pigidio]
		pos_long = float(np.clip(((ctr - center) @ axis - pmin) / p_range, 0.0, 1.0))

		# Proyección lateral del centroide
		perp_proj = float((ctr - center) @ perp) # positivo a la derecha, negativo a la izquierda, 0 en el centro

		# Elongación en el eje corporal
		proj_along = (coords_r - center) @ axis
		proj_perp_r = (coords_r - center) @ perp
		std_along = float(np.std(proj_along)) + 1e-6
		std_perp = float(np.std(proj_perp_r)) + 1e-6

		slender = std_along / std_perp # >1 → alargado, <1 → ancho

		extent_along = float(proj_along.max() - proj_along.min()) + 1e-6
		extent_perp = float(proj_perp_r.max() - proj_perp_r.min()) + 1e-6

		width_ratio = extent_perp / extent_along  # >1 -> más ancho que largo

		# Área relativa al cuerpo
		body_area = float(body_bool.sum())
		mask_area = float(res_bool.sum())
		rel_area = mask_area / (body_area + 1e-8) # fracción del cuerpo cubierta por la máscara

		# Contacto con el borde del cuerpo
		h, w = body_bool.shape
		pad = np.pad(body_bool, 1, constant_values=False)
		border = np.zeros_like(body_bool, dtype=bool)
		for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
			border |= ~pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
		body_border = body_bool & border
		edge_touch = float((res_bool & body_border).sum()) / (mask_area + 1e-8) # fracción de la máscara que toca el borde del cuerpo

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
		scores: dict[str, float] = {}

		# --- Cefalón ---
		# Filtros: centroide por encima de la mitad y área relativa mínima del 20%
		if pos_long <= 0.50 and rel_area >= 0.20:
			ant_bonus = float(np.clip(1.0 - pos_long / 0.70, 0.0, 1.0)) # mejor cuanto más cerca del extremo anterior
			area_bonus = max(0.0, 1.0 - abs(rel_area - 0.30) / 0.20) # mejor cuanto más cerca del área objetivo
			edge_bonus = float(np.clip(edge_touch / 0.15, 0.0, 1.0)) # mejor cuanto más contacto con el borde
			width_bonus = float(np.clip((width_ratio - 0.8) / 1.2, 0.0, 1.0)) # mejor cuanto más ancho que largo (semicircular)
			sc = (
				0.30 * ant_bonus
				+ 0.40 * width_bonus
				+ 0.20 * edge_bonus
				+ 0.10 * area_bonus
			)
			# Umbral mínimo para asignar posible etiqueta de cefalón
			if sc >= 0.30:
				scores["Cefalón"] = float(np.clip(sc, 0.0, 1.0)) # score entre 0 y 1

		# --- Tórax ---
		# Esperamos tórax céntrico y no excesivamente fino (no es lóbulo axial)
		if lateral_norm <= 0.40 and mask_width_frac >= 0.30:
			band_t = max(0.0, 1.0 - abs(pos_long - 0.60) / 0.30) # mejor cuanto más cerca del centro longitudinal
			area_bonus_t = max(0.0, 1.0 - abs(rel_area - 0.40) / 0.40) # mejor cuanto más cerca del área objetivo
			edge_clip_t = float(np.clip(edge_touch / 0.15, 0.0, 1.0)) # mejor cuanto más contacto con el borde
			center_bonus_t = float(np.clip(1.0 - lateral_norm / 0.35, 0.0, 1.0)) # mejor cuanto más centrado lateralmente
			sc_torax = (
				0.15 * band_t
				+ 0.25 * area_bonus_t
				+ 0.25 * edge_clip_t
				+ 0.20 * center_bonus_t
				+ 0.15 * mask_width_frac
			)
			scores["Tórax"] = float(np.clip(sc_torax, 0.0, 1.0))

		# --- Pigidio ---
		# Centroide en la parte posterior, área pequeña
		if pos_long > 0.50 and rel_area < 0.40:
			post_bonus = float(np.clip((pos_long - 0.60) / 0.35, 0.0, 1.0)) # mejor cuanto más cerca del extremo posterior
			area_bonus_p = max(0.0, 1.0 - abs(rel_area - 0.10) / 0.20) # mejor cuanto más cerca del área objetivo
			width_bonus_p = float(np.clip((width_ratio - 0.8) / 1.2, 0.0, 1.0)) # mejor cuanto más ancho que largo
			edge_bonus_p = float(np.clip(edge_touch / 0.15, 0.0, 1.0)) # mejor cuanto más contacto con el borde
			sc_pig = (
				0.40 * post_bonus
				+ 0.30 * width_bonus_p
				+ 0.20 * edge_bonus_p
				+ 0.10 * area_bonus_p
			)
			scores["Pigidio"] = float(np.clip(sc_pig, 0.0, 1.0))

		# --- Glabela ---
		# Región interna del cefalón: anterior, pequeña, céntrica y sin tocar borde exterior
		if pos_long <= 0.45 and rel_area <= 0.20 and lateral_norm <= 0.30:
			inside_cephalon_bonus = float(np.clip(1.0 - pos_long / 0.45, 0.0, 1.0))
			non_edge_bonus = float(np.clip(1.0 - edge_touch / 0.08, 0.0, 1.0))
			small_area_bonus = max(0.0, 1.0 - abs(rel_area - 0.07) / 0.07)
			compact_bonus = float(np.clip(1.0 - abs(width_ratio - 0.95) / 0.45, 0.0, 1.0))
			center_bonus_g = float(np.clip(1.0 - lateral_norm / 0.22, 0.0, 1.0))
			sc_glabela = (
				0.30 * inside_cephalon_bonus
				+ 0.30 * non_edge_bonus
				+ 0.20 * small_area_bonus
				+ 0.10 * compact_bonus
				+ 0.10 * center_bonus_g
			)
			scores["Glabela"] = float(np.clip(sc_glabela, 0.0, 1.0))

		# --- Lóbulo axial ---
		# Más estrecho y alargado longitudinalmente que el tórax
		if 0.18 <= pos_long <= 0.92 and lateral_norm <= 0.38:
			shape_bonus = float(np.clip((slender - 1.2) / 3.0, 0.0, 1.0)) # mejor cuanto más alargado que ancho
			center_bonus = float(np.clip(1.0 - lateral_norm / 0.20, 0.0, 1.0)) # mejor cuanto más centrado lateralmente
			narrow_bonus_ax = float(np.clip((0.55 - mask_width_frac) / 0.35, 0.0, 1.0)) # mejor cuanto más estrecho que el tórax
			sc_axial = (
				0.30 * shape_bonus
				+ 0.35 * center_bonus
				+ 0.35 * narrow_bonus_ax
			)
			scores["Lóbulo axial"] = float(np.clip(sc_axial, 0.0, 1.0))

		# --- Pleurales ---
		# Regiones laterales, finas y que tocan el borde, con forma más vertical que horizontal
		if rel_area >= 0.15 and lateral_norm >= 0.20:
			shape_bonus = float(np.clip((slender - 0.9) / 0.3, 0.0, 1.0)) # mejor cuanto más alargado que ancho
			edge_bonus_pl = float(np.clip(edge_touch / 0.20, 0.0, 1.0)) # mejor cuanto más contacto con el borde
			lateral_bonus = float(np.clip((lateral_norm - 0.18) / 0.45, 0.0, 1.0)) # mejor cuanto más lateral, pero con un margen para no penalizar demasiado regiones algo centradas
			narrow_bonus = float(np.clip((0.62 - mask_width_frac) / 0.42, 0.0, 1.0)) # mejor cuanto más estrecho que el tórax
			sc_pl = float(
				np.clip(
					0.30 * shape_bonus
					+ 0.30 * edge_bonus_pl
					+ 0.20 * lateral_bonus
					+ 0.20 * narrow_bonus,
					0.0,
					1.0,
				)
			)
			if perp_proj < 0:
				scores["Lóbulo pleural izquierdo"] = sc_pl
			else:
				scores["Lóbulo pleural derecho"] = sc_pl

		if not scores:
			return None

		# Ordenar puntuaciones
		ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
		best_label, best_score = ordered[0]
		second_score = ordered[1][1] if len(ordered) > 1 else 0.0
		margin = best_score - second_score

		print(f"Scores: {scores}, best: {best_label} ({best_score:.3f}), margin: {margin:.3f}")

		# Filtro de confianza base
		min_confidence = 0.35

		# Para pleurales relajamos umbral por mayor irregularidad geométrica
		if best_label in {"Lóbulo pleural izquierdo", "Lóbulo pleural derecho"}:
			min_confidence = 0.40

		# Si el score es bajo, no se asigna etiqueta. Esto evita falsos positivos en casos dudosos.
		if best_score < min_confidence:
			return None

		return best_label

	except Exception:
		return None
