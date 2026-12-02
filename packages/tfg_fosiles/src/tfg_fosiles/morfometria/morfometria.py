from ..contorno.contorno import obtener_contorno
import cv2
import numpy as np
import matplotlib.pyplot as plt

class Medidor:
    """
    Clase para calcular medidas sobre una imagen.
    """

    def __init__(self):
        self.contorno = None
        self.bbox = None

    def calcular_ancho_alto(self, mascara, px_mm):
        """
        Calcula el ancho y alto en milímetros de la bounding box del contorno de una máscara
        a partir de la relación px/mm.

        :param mascara: Máscara.
        :param px_mm: Valor de la relación px/mm de la imagen.
        """
        self.contorno = obtener_contorno(mascara)
        self.bbox = cv2.boundingRect(self.contorno) # x, y, w, h
        bbox_w_mm = self.bbox[2] / px_mm
        bbox_h_mm = self.bbox[3] / px_mm
        return bbox_w_mm, bbox_h_mm

    def calcular_medidas_mascara(self, mascara, px_mm):
        """
        Recorre la máscara fila a fila y columna a columna para encontrar la zona
        más ancha y la más alta de la máscara real (no de la bounding box).

        Devuelve un diccionario con las líneas de medición y los valores en mm:
        {
            "ancho_mm": float,
            "alto_mm": float,
            "linea_ancho": {"p1": (x1, y), "p2": (x2, y)},   # fila más ancha
            "linea_alto":  {"p1": (x, y1), "p2": (x, y2)},   # columna más alta
            "area_mm2": float,
            "perimetro_mm": float
        }
        """
        binaria = (mascara > 0).astype(np.uint8)

        # --- Fila más ancha ---
        max_ancho_px = 0
        mejor_fila = 0
        mejor_x_min = 0
        mejor_x_max = 0

        for y in range(binaria.shape[0]):
            fila = binaria[y]
            indices = np.where(fila > 0)[0]
            if len(indices) == 0:
                continue
            x_min, x_max = int(indices[0]), int(indices[-1])
            ancho = x_max - x_min
            if ancho > max_ancho_px:
                max_ancho_px = ancho
                mejor_fila = y
                mejor_x_min = x_min
                mejor_x_max = x_max

        # --- Columna más alta ---
        max_alto_px = 0
        mejor_col = 0
        mejor_y_min = 0
        mejor_y_max = 0

        for x in range(binaria.shape[1]):
            col = binaria[:, x]
            indices = np.where(col > 0)[0]
            if len(indices) == 0:
                continue
            y_min, y_max = int(indices[0]), int(indices[-1])
            alto = y_max - y_min
            if alto > max_alto_px:
                max_alto_px = alto
                mejor_col = x
                mejor_y_min = y_min
                mejor_y_max = y_max

        cnt = obtener_contorno(binaria)
        area_mm2 = None
        perimetro_mm = None
        if cnt is not None:
            area_px = float(cv2.contourArea(cnt))
            perim_px = float(cv2.arcLength(cnt, True))
            area_mm2 = round(area_px / (px_mm ** 2), 2)
            perimetro_mm = round(perim_px / px_mm, 2)

        return {
            "ancho_mm": round(max_ancho_px / px_mm, 2),
            "alto_mm": round(max_alto_px / px_mm, 2),
            "area_mm2": area_mm2,
            "perimetro_mm": perimetro_mm,
            "linea_ancho": {
                "p1": (mejor_x_min, mejor_fila),
                "p2": (mejor_x_max, mejor_fila),
            },
            "linea_alto": {
                "p1": (mejor_col, mejor_y_min),
                "p2": (mejor_col, mejor_y_max),
            },
        }

    def visualizar_mediciones(self, imagen, mascara, ancho_mm, alto_mm):
        """
        Visualiza la segmentación y las mediciones de ancho y alto sobre la imagen.
        """
        # 1. Obtener datos de la Bounding Box
        x, y, w, h = self.bbox

        # 2. Preparar imagen para dibujo
        imagen_dibujo = imagen.copy()
        color_bbox = (255, 0, 0)      # Azul (en RGB para plt)
        color_lineas = (0, 255, 0)    # Verde
        grosor = 2

        # Dibujar el rectángulo AABB
        cv2.rectangle(imagen_dibujo, (x, y), (x + w, y + h), color_bbox, grosor)

        # --- Dibujar líneas de medición ---
        # Línea de ANCHO (horizontal, centrada en la caja)
        cv2.line(imagen_dibujo, (x, y + h // 2), (x + w, y + h // 2), color_lineas, grosor)
        
        # Línea de ALTO (vertical, centrada en la caja)
        cv2.line(imagen_dibujo, (x + w // 2, y), (x + w // 2, y + h), color_lineas, grosor)

        # 3. Mostrar con Matplotlib
        plt.figure(figsize=(14, 7))

        # Subplot 1: Máscara SAM
        plt.subplot(1, 2, 1)
        plt.title("Segmentación SAM")
        plt.imshow(imagen)
        img_mask = np.zeros((mascara.shape[0], mascara.shape[1], 4))
        img_mask[mascara] = [0.0, 0.8, 1.0, 0.4]  # Cian con transparencia
        plt.imshow(img_mask)
        plt.axis('off')

        # Subplot 2: Mediciones
        plt.subplot(1, 2, 2)
        plt.title(f"Mediciones: {ancho_mm:.2f}mm x {alto_mm:.2f}mm")
        plt.imshow(imagen_dibujo)
        
        # Añadir etiquetas de texto con Matplotlib para que sean más legibles que con cv2.putText
        plt.text(x + w//2, y - 10, f"Ancho: {ancho_mm:.2f} mm", color='white', 
                fontsize=10, fontweight='bold', bbox=dict(facecolor='green', alpha=0.6))
        
        plt.text(x + w + 10, y + h//2, f"Alto: {alto_mm:.2f} mm", color='white', 
                fontsize=10, fontweight='bold', bbox=dict(facecolor='green', alpha=0.6), rotation=270)

        plt.axis('off')
        plt.tight_layout()
        plt.show()