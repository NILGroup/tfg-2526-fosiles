from src.contornos import contornos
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
        self.contorno = contornos.obtener_contorno(mascara)
        self.bbox = cv2.boundingRect(self.contorno) # x, y, w, h
        bbox_w_mm = self.bbox[2] / px_mm
        bbox_h_mm = self.bbox[3] / px_mm
        return bbox_w_mm, bbox_h_mm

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