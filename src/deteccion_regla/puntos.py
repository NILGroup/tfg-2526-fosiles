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
    def __init__(self, distance_min=50, sigma_suavizado=2):
        self.distance_min = distance_min
        self.sigma_suavizado = sigma_suavizado

    def _obtener_bbox(self, mask):
        y_indices, x_indices = np.where(mask > 0)
        return (np.min(x_indices), np.max(x_indices), np.min(y_indices), np.max(y_indices)) if len(y_indices) > 0 else None

    def _calcular_roi(self, image, mask):
        bbox = self._obtener_bbox(mask)
        if not bbox: return None, 0, 0
        x_min, x_max, y_min, y_max = bbox
        roi = image[y_min:y_max, x_min:x_max]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) if len(roi.shape) == 3 else roi
        return roi_gray, roi_gray.shape[0], roi_gray.shape[1]

    def _obtener_perfil(self, roi_gray, es_horizontal):
        perfil = np.mean(roi_gray, axis=0) if es_horizontal else np.mean(roi_gray, axis=1)
        perfil = 255 - perfil 
        perfil = (perfil - np.min(perfil)) / (np.max(perfil) - np.min(perfil) + 1e-6)
        return gaussian_filter1d(perfil, sigma=self.sigma_suavizado)

    def _encontrar_picos_logicos(self, perfil):
        # 1. Encontrar picos "fuertes" (anclajes) para aprender la distancia
        anchors, props = find_peaks(perfil, height=0.4, distance=self.distance_min, prominence=0.2)
        
        if len(anchors) < 2:
            # Si no hay suficientes anclajes, intentamos una detección más sensible
            anchors, _ = find_peaks(perfil, height=0.2, distance=self.distance_min, prominence=0.1)
            if len(anchors) < 2: return anchors

        # 2. Calcular la cadencia de la regla (distancia entre marcas)
        paso_mediana = np.median(np.diff(anchors))
        
        # 3. Escaneo Integral: Proyectar la rejilla en AMBAS direcciones desde un ancla central
        # Esto cubrirá huecos intermedios, el inicio y el final.
        start_anchor = anchors[len(anchors)//2]
        
        # Proyectar hacia la izquierda y hacia la derecha
        puntos_teoricos = []
        for direccion in [-1, 1]:
            curr = start_anchor
            while 0 <= curr < len(perfil):
                puntos_teoricos.append(curr)
                curr += direccion * paso_mediana
        
        # 4. Validar cada punto teórico buscando el máximo local real cercano
        final_peaks = []
        radio_busqueda = int(paso_mediana * 0.25)
        
        for pt in np.unique(puntos_teoricos):
            idx = int(round(pt))
            rango_min = max(0, idx - radio_busqueda)
            rango_max = min(len(perfil), idx + radio_busqueda)
            
            if rango_max > rango_min:
                segmento = perfil[rango_min:rango_max]
                # Si hay un bulto (valor razonable), nos quedamos con su centro real
                if np.max(segmento) > 0.15: 
                    mejor_pico_local = np.argmax(segmento) + rango_min
                    final_peaks.append(mejor_pico_local)

        # 5. Limpieza final: eliminar duplicados muy cercanos
        final_peaks = np.sort(final_peaks)
        if len(final_peaks) == 0: return []
        
        resultado = [final_peaks[0]]
        for p in final_peaks[1:]:
            if p - resultado[-1] > self.distance_min * 0.8:
                resultado.append(p)
                
        return np.array(resultado)

    def analizar(self, image, mask, mm_por_marca=10, visualizar=False):
        roi_gray, h, w = self._calcular_roi(image, mask)
        if roi_gray is None: return 0.0, 0
        
        es_horizontal = w > h
        perfil = self._obtener_perfil(roi_gray, es_horizontal)
        
        # Aplicamos la nueva lógica de barrido integral
        peaks = self._encontrar_picos_logicos(perfil)
        
        if len(peaks) < 2: return 0.0, 0
        
        px_por_mm = np.median(np.diff(peaks)) / mm_por_marca

        if visualizar:
            self.mostrar_resultados(roi_gray, perfil, peaks, px_por_mm, es_horizontal)

        return px_por_mm, len(peaks)

    def mostrar_resultados(self, roi_gray, perfil, peaks, px_por_mm, es_horizontal):
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(roi_gray, cmap='gray')
        for p in peaks:
            if es_horizontal: plt.axvline(x=p, color='r', ls='--', alpha=0.5)
            else: plt.axhline(y=p, color='r', ls='--', alpha=0.5)
        plt.title(f"Barrido Integral: {len(peaks)} marcas detectadas")

        plt.subplot(1, 2, 2)
        plt.plot(perfil, label='Perfil')
        plt.plot(peaks, perfil[np.clip(peaks.astype(int), 0, len(perfil)-1)], "rx", markersize=10)
        plt.axhline(y=0.15, color='g', ls=':', label='Umbral mínimo')
        plt.legend()
        plt.show()