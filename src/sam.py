from segment_anything import sam_model_registry
from segment_anything import SamAutomaticMaskGenerator
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np

"""
NOTA: para instalar la librería segment_anything, recomendamos seguir las intrucciones de 
instalación de su repositorio de GitHub: https://github.com/facebookresearch/segment-anything
"""

def cargar_modelo(ruta_sam_checkpoint = "sam_vit_h_4b8939.pth"):
    """
    Carga el modelo SAM a partir de los pesos que deben haber sido
    previemente descargados.
    Pueden descargarse con el siguiente comando:
    `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth'`
    Se usará ViT-H SAM model, pues es el más común.
    """
    model_type = "vit_h"
    sam = sam_model_registry[model_type](checkpoint=ruta_sam_checkpoint)
    return sam

def habilitar_gpu(sam_model):
    """
    Habilita la ejecución en GPU si está disponible.
    
    :param sam_model: Modelo SAM
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam_model.to(device=device)
    print(f"Se va a ejecutar en: {device}")

def cargar_mask_generator(sam_model):
    """Inicializa el mask generator."""
    mask_generator = SamAutomaticMaskGenerator(sam_model)
    return mask_generator

def generar_mascaras(image_path, sam_model):
    """
    Genera máscaras de forma automática sobre una imagen con el `SamAutomaticMaskGenerator`.
    
    :param image_path: Ruta de la imagen
    :param sam_model: Modelo SAM
    :returns masks: Todas las máscaras generadas
    """
    mask_generator = cargar_mask_generator(sam_model)
    try:
        # Cargar imagen
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        print("Generando máscaras automáticas...")
        masks = mask_generator.generate(image) # genera las máscaras con SAM

        print(f"Se encontraron {len(masks)} máscaras totales.")
        return masks
    except Exception as e:
        print(f"Error procesando {image_path}: {e}")
        return None
    
def filtrar_mascara_trilobite(image_path, masks):
    """
    A partir de todas las máscaras generadas, filtra la más precisa para
    delimitar el fósil de trilobite completo. Selecciona la mejor máscara
    por tamaño y posición dentro de la imagen.
    
    :param image_path: Ruta de la imagen
    :param masks: Máscaras generadas
    :returns image: Imagen
    :returns best_mask: Mejor máscara encontrada
    """

    # Cargar imagen
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # --- LÓGICA DE FILTRADO (HEURÍSTICA) ---
    height, width, _ = image.shape
    area_total = height * width
    center_point = np.array([width/2, height/2])

    candidatos = []

    for m in masks:
        mask_area = m['area']
        bbox = m['bbox'] # [x, y, w, h]

        # Filtro 1: TAMAÑO
        # El trilobite debe ocupar entre el 5% y el 80% de la imagen
        if mask_area < (area_total * 0.05) or mask_area > (area_total * 0.80):
            continue

        # Filtro 2: POSICIÓN (distancia al centro)
        # Calcula el centro de la caja delimitadora de la máscara
        box_center_x = bbox[0] + bbox[2]/2
        box_center_y = bbox[1] + bbox[3]/2
        dist_to_center = np.linalg.norm(np.array([box_center_x, box_center_y]) - center_point)

        # Se guarda el candidato: (distancia, máscara)
        candidatos.append((dist_to_center, m))

    if not candidatos:
        return image, -1

    # Ordenar candidatos: el que esté más cerca del centro gana
    candidatos.sort(key=lambda x: x[0])

    best_mask = candidatos[0][1]['segmentation']

    return image, best_mask

def mostrar_mascara_trilobite(image, mask):
    plt.figure(figsize=(14, 10))

    # ---- Subplot 1: imagen original ----
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Imagen original")
    plt.axis("off")

    # ---- Subplot 2: imagen con máscara ----
    plt.subplot(1, 2, 2)
    plt.imshow(image)

    # Superponer máscara
    img_mask = np.zeros((mask.shape[0], mask.shape[1], 4))
    img_mask[mask] = [0.0, 0.8, 1.0, 0.4]  # color + transparencia
    plt.imshow(img_mask)

    plt.title("Mejor máscara")
    plt.axis("off")

    plt.show()

def segmentar_trilobite(image_path, masks):
    image, best_mask = filtrar_mascara_trilobite(image_path, masks)
    if best_mask == -1:
        print("No se encontró una máscara adecuada.")
        print("Se muestra la imagen original (debug)")
        plt.figure(figsize=(10,10))
        plt.imshow(image)
        plt.show()
    else:
        mostrar_mascara_trilobite(image, best_mask)
    