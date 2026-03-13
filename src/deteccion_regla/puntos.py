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

class AnalizadorRegla:
    def __init__(self, height_min=0.3, distance_min=10, prominence=0.2):
        """
        Inicializa el analizador de reglas.
        
        Args:
            height_min (float): Altura mínima normalizada para considerar un pico (0.0 a 1.0).
            distance_min (int): Distancia mínima en píxeles entre marcas.
            prominence (float): Prominencia vertical requerida para un pico.
        """
        self.peaks = None # Marcas detectadas (find_peaks)
        self.distancias = None # Distancias entre marcas consecutivas
        self.px_por_mm = None # Relación píxeles por milímetro calculada
        self.es_horizontal = None # Orientación de la regla (True=horizontal, False=vertical)

        # Parámetros de detección de picos para la función find_peaks
        self.height_min = height_min
        self.distance_min = distance_min
        self.prominence = prominence

    def _obtener_bbox(self, mask):
        """Obtiene las coordenadas del rectángulo que encierra la máscara."""
        y_indices, x_indices = np.where(mask > 0)
        if len(y_indices) == 0:
            return None
        
        y_min, y_max = np.min(y_indices), np.max(y_indices)
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        return x_min, x_max, y_min, y_max

    def _calcular_roi(self, image, mask):
        """Recorta la región de interés basada en la máscara."""
        bbox = self._obtener_bbox(mask)
        if bbox is None:
            return None, 0, 0

        x_min, x_max, y_min, y_max = bbox
        
        # Recorte
        roi = image[y_min:y_max, x_min:x_max]
        
        # Conversión a gris si es necesario
        if len(roi.shape) == 3:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        else:
            roi_gray = roi

        h_roi, w_roi = roi_gray.shape
        return roi_gray, h_roi, w_roi

    def _determinar_orientacion(self, h_roi, w_roi):
        """Devuelve True si es horizontal, False si es vertical."""
        return w_roi > h_roi

    def _obtener_perfil(self, roi_gray, es_horizontal):
        """Colapsa la imagen 2D en un perfil de intensidad 1D."""
        if es_horizontal:
            # Promedio de columnas (axis 0) -> Arreglo de tamaño W
            perfil = np.mean(roi_gray, axis=0)
        else:
            # Promedio de filas (axis 1) -> Arreglo de tamaño H
            perfil = np.mean(roi_gray, axis=1)

        # Invertir y normalizar
        perfil_invertido = 255 - perfil
        min_val = np.min(perfil_invertido)
        max_val = np.max(perfil_invertido)
        
        # Evitar división por cero si la imagen es plana
        if max_val - min_val == 0:
            return np.zeros_like(perfil_invertido)

        perfil_norm = (perfil_invertido - min_val) / (max_val - min_val)
        return perfil_norm

    def _encontrar_picos(self, perfil):
        """Detecta las marcas negras usando scipy."""
        # Se usan los parámetros configurados en __init__
        peaks, _ = find_peaks(
            perfil, 
            height=self.height_min, 
            distance=self.distance_min, 
            prominence=self.prominence
        )
        return peaks
    
    def calcular_escala_referencia(self, mask):
        """Genera una escala de referencia de 1mm a partir del ratio px/mm calculado.
        El objetivo es mostrar una escala visual en la imagen original para validar la detección."""
        if len(self.peaks) < 2:
            return None

        # Elegir el par de marcas consecutivas más representativo de 1 mm
        idx_par = int(np.argmin(np.abs(self.distancias - self.px_por_mm)))
        p1 = int(self.peaks[idx_par])
        p2 = int(self.peaks[idx_par + 1])

        bbox = self._obtener_bbox(mask)
        if bbox is None:
            return None
            
        x_min, x_max, y_min, y_max = bbox

        escala_ref = {
            "orientation": "horizontal" if self.es_horizontal else "vertical",
            "x_min": int(x_min),
            "x_max": int(x_max),
            "y_min": int(y_min),
            "y_max": int(y_max),
        }

        if self.es_horizontal:
            escala_ref["mark_1"] = {"x": int(x_min + p1)}
            escala_ref["mark_2"] = {"x": int(x_min + p2)}
        else:
            escala_ref["mark_1"] = {"y": int(y_min + p1)}
            escala_ref["mark_2"] = {"y": int(y_min + p2)}

        return escala_ref

    def mostrar_resultados(self, roi_gray, perfil, peaks, px_por_mm, es_horizontal):
        """Visualiza el proceso de detección."""
        plt.figure(figsize=(12, 6))
        
        # 1. Imagen recortada con líneas
        plt.subplot(1, 2, 1)
        plt.imshow(roi_gray, cmap='gray')
        
        if es_horizontal:
            for p in peaks:
                plt.axvline(x=p, color='r', linestyle='--', alpha=0.5)
            plt.title(f"Regla detectada - Horizontal ({len(peaks)} marcas)")
        else:
            for p in peaks:
                plt.axhline(y=p, color='r', linestyle='--', alpha=0.5)
            plt.title(f"Regla detectada - Vertical ({len(peaks)} marcas)")

        # 2. Perfil de intensidad
        plt.subplot(1, 2, 2)
        plt.plot(perfil, label='Intensidad (Invertido)')
        plt.plot(peaks, perfil[peaks], "x", color='r', label='Marcas negras')
        plt.title(f"Escala: {px_por_mm:.2f} px/mm")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def analizar(self, image, mask, visualizar=False):
        """
        Método principal para ejecutar el análisis.
        Procesa la regla detectada para calcular la relación px/mm.
        Asume: 1 franja negra + 1 franja blanca = 1 mm.
        
        Returns:
            px_por_mm (float): Píxeles por milímetro.
            num_marcas (int): Cantidad de marcas detectadas.
        """
        # 1. Preparar ROI
        roi_gray, h, w = self._calcular_roi(image, mask)
        
        if roi_gray is None:
            raise ValueError("No se pudo extraer la ROI de la máscara proporcionada.")

        # 2. Perfilado
        self.es_horizontal = self._determinar_orientacion(h, w)
        perfil = self._obtener_perfil(roi_gray, self.es_horizontal)

        # 3. Detección
        self.peaks = self._encontrar_picos(perfil)

        if len(self.peaks) < 2:
            return 0.0, 0

        # 4. Cálculo
        self.distancias = np.diff(self.peaks) # diff calcula la diferencia entre el elemento i y el i+1
        self.px_por_mm = np.median(self.distancias) # Usamos la MEDIANA para mayor robustez frente a outliers

        # 5. Visualización opcional
        if visualizar:
            self.mostrar_resultados(roi_gray, perfil, self.peaks, self.px_por_mm, self.es_horizontal)

        return self.px_por_mm, len(self.peaks)
