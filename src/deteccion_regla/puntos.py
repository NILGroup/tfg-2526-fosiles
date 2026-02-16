"""
MÓDULO: Analizador de escala (AnalizadorRegla)
---------------------------------------------------------
PROPÓSITO:
Calcular la relación de píxeles por milímetro (px/mm) en una imagen mediante 
el análisis de una regla o escala graduada. Es esencial para realizar mediciones 
morfológicas precisas sobre objetos independientemente de la distancia de la cámara.

FUNCIONAMIENTO:
La clase utiliza un enfoque de "perfilado de intensidad". Extrae la Región de 
Interés (ROI) definida por una máscara, colapsa la información 2D en una señal 
1D y detecta las marcas de la regla como picos de intensidad (puntos oscuros).

FLUJO DE TRABAJO:
1. Localización (BBOX): Encuentra los límites espaciales de la regla en la máscara.
2. Orientación: Determina automáticamente si la regla es horizontal o vertical 
   según las dimensiones del recorte.
3. Perfilado (1D): Promedia la intensidad de los píxeles para generar una señal 
   limpia, invirtiendo los valores para que las marcas negras sean "picos".
4. Detección de Picos (Signal Processing): Usa 'scipy.signal.find_peaks' con 
   parámetros de prominencia y distancia para identificar cada marca de 1mm.
5. Estimación Robusta: Calcula la distancia entre picos y utiliza la MEDIANA 
   estadística para obtener el factor px/mm, minimizando el error por marcas 
   borrosas o ruido.
6. Visualización: Genera gráficas comparativas entre la imagen real y la señal 
   procesada con los picos marcados.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

class AnalizadorRegla:
    def __init__(self,
                 height_min=0.1,          
                 distance_min=10,
                 prominence=0.05,         
                 sigma_suavizado=2):
        """
        Analizador robusto de reglas graduadas.
        """
        self.height_min = height_min
        self.distance_min = distance_min
        self.prominence = prominence
        self.sigma_suavizado = sigma_suavizado

    # ---------------------------------------------------
    # BBOX
    # ---------------------------------------------------
    def _obtener_bbox(self, mask):
        y_indices, x_indices = np.where(mask > 0)
        if len(y_indices) == 0:
            return None

        return (
            np.min(x_indices),
            np.max(x_indices),
            np.min(y_indices),
            np.max(y_indices)
        )

    # ---------------------------------------------------
    # ROI
    # ---------------------------------------------------
    def _calcular_roi(self, image, mask):
        bbox = self._obtener_bbox(mask)
        if bbox is None:
            return None, 0, 0

        x_min, x_max, y_min, y_max = bbox
        roi = image[y_min:y_max, x_min:x_max]

        if len(roi.shape) == 3:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        else:
            roi_gray = roi

        return roi_gray, roi_gray.shape[0], roi_gray.shape[1]

    # ---------------------------------------------------
    # ORIENTACIÓN
    # ---------------------------------------------------
    def _determinar_orientacion(self, h_roi, w_roi):
        return w_roi > h_roi

    # ---------------------------------------------------
    # PERFIL 1D + SUAVIZADO
    # ---------------------------------------------------
    def _obtener_perfil(self, roi_gray, es_horizontal):
        if es_horizontal:
            perfil = np.mean(roi_gray, axis=0)
        else:
            perfil = np.mean(roi_gray, axis=1)

        perfil = 255 - perfil  # invertimos para que lo oscuro sea pico

        # Normalización
        min_val = np.min(perfil)
        max_val = np.max(perfil)

        if max_val - min_val == 0:
            return np.zeros_like(perfil)

        perfil = (perfil - min_val) / (max_val - min_val)

        # Suavizado Gaussiano para quitar ruido de la piedra/papel
        perfil = gaussian_filter1d(perfil, sigma=self.sigma_suavizado)

        return perfil

    # ---------------------------------------------------
    # REFINAMIENTO SUBPÍXEL
    # ---------------------------------------------------
    def _refinar_pico_subpixel(self, perfil, peak):
        if peak <= 0 or peak >= len(perfil) - 1:
            return peak

        y1 = perfil[peak - 1]
        y2 = perfil[peak]
        y3 = perfil[peak + 1]

        denom = (y1 - 2 * y2 + y3)
        if denom == 0:
            return peak

        desplazamiento = 0.5 * (y1 - y3) / denom
        return peak + desplazamiento

    # ---------------------------------------------------
    # DETECCIÓN ROBUSTA 
    # ---------------------------------------------------
    def _encontrar_picos(self, perfil):
        # 1. Detección base
        peaks, props = find_peaks(
            perfil,
            height=self.height_min,
            distance=self.distance_min,
            prominence=self.prominence
        )

        if len(peaks) == 0:
            return np.array([])

        # 2. Filtrado Inteligente: 
        altura_maxima = np.max(perfil[peaks])
        umbral_altura = altura_maxima * 0.20  
        peaks = peaks[perfil[peaks] >= umbral_altura]

        # 3. Refinamiento subpíxel para exactitud máxima
        peaks_refinados = np.array([
            self._refinar_pico_subpixel(perfil, p) for p in peaks
        ])

        return np.sort(peaks_refinados)

    # ---------------------------------------------------
    # RECONSTRUCCIÓN DE MARCAS PERDIDAS
    # ---------------------------------------------------
    def _reconstruir_marcas(self, peaks):
        if len(peaks) < 2:
            return peaks

        distancias = np.diff(peaks)
        mediana = np.median(distancias)

        peaks_completos = [peaks[0]]

        for i in range(len(distancias)):
            # Si hay un hueco anormalmente grande, asume que falta una marca y la interpola
            if distancias[i] > 1.6 * mediana:
                peaks_completos.append(peaks[i] + mediana)

            peaks_completos.append(peaks[i + 1])

        return np.array(peaks_completos)

    # ---------------------------------------------------
    # VISUALIZACIÓN
    # ---------------------------------------------------
    def mostrar_resultados(self, roi_gray, perfil, peaks, px_por_mm, es_horizontal):
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.imshow(roi_gray, cmap='gray')

        if es_horizontal:
            for p in peaks:
                plt.axvline(x=p, color='r', linestyle='--', alpha=0.6)
            plt.title(f"Regla detectada - Horizontal ({len(peaks)} marcas)")
        else:
            for p in peaks:
                plt.axhline(y=p, color='r', linestyle='--', alpha=0.6)
            plt.title(f"Regla detectada - Vertical ({len(peaks)} marcas)")

        plt.subplot(1, 2, 2)
        plt.plot(perfil, label='Perfil suavizado')
        plt.plot(peaks, perfil[np.clip(peaks.astype(int), 0, len(perfil)-1)],
                 "x", color='r', markersize=8, label='Marcas')
        plt.title(f"Escala final: {px_por_mm:.2f} px/mm")
        plt.legend()

        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # MÉTODO PRINCIPAL
    # ---------------------------------------------------
    def analizar(self, image, mask, visualizar=False, mm_por_marca=10):
        """
        mm_por_marca: Distancia real en milímetros entre cada marca negra.
        Pon 10 si las franjas son de 1 centímetro. Pon 1 si son milímetros.
        """
        roi_gray, h, w = self._calcular_roi(image, mask)

        if roi_gray is None:
            raise ValueError("No se pudo extraer la ROI.")

        es_horizontal = self._determinar_orientacion(h, w)
        perfil = self._obtener_perfil(roi_gray, es_horizontal)
        
        # 1. Buscar marcas visibles
        peaks = self._encontrar_picos(perfil)

        if len(peaks) < 2:
            return 0.0, 0

        # 2. Reconstruir si falta alguna por mal contraste
        peaks = self._reconstruir_marcas(peaks)

        if len(peaks) < 2:
            return 0.0, 0

        # 3. Calcular la escala (px/mm) real
        distancias = np.diff(peaks)
        distancia_mediana_px = np.median(distancias)
        px_por_mm = distancia_mediana_px / mm_por_marca

        if visualizar:
            self.mostrar_resultados(
                roi_gray, perfil, peaks, px_por_mm, es_horizontal
            )

        return px_por_mm, len(peaks)