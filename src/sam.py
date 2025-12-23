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
    print("Modelo SAM cargado.")
    return sam

def habilitar_gpu(sam_model):
    """
    Habilita la ejecución en GPU si está disponible.
    
    :param sam_model: Modelo SAM
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam_model.to(device=device)
    print(f"Se va a ejecutar en: {device}.")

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

    candidato_cuerpo = None
    max_score = 0

    for m in masks:
        mask_area = m['area']
        bbox = m['bbox'] # [x, y, w, h]
        x, y, w, h = m['bbox']

        # Si la máscara toca los bordes de la imagen (con un margen de 2px), es FONDO.
        toca_borde = (x <= 2) or (y <= 2) or ((x + w) >= width - 2) or ((y + h) >= height - 2)
        if toca_borde:
            continue # Saltamos esta iteración

        # Filtro 1: TAMAÑO
        # El trilobite debe ocupar entre el 5% y el 80% de la imagen
        if mask_area < (area_total * 0.05) or mask_area > (area_total * 0.80):
            continue

        # Filtro 2: POSICIÓN (distancia al centro)
        # Calcula el centro de la caja delimitadora de la máscara
        box_center_x = bbox[0] + bbox[2]/2
        box_center_y = bbox[1] + bbox[3]/2
        dist_to_center = np.linalg.norm(np.array([box_center_x, box_center_y]) - center_point)

        # Heurística: máscaras grandes y centradas
        if (h*w * 0.20) < mask_area < (h*w * 0.70):
            score = mask_area / (dist_to_center + 1) # +1 para evitar div/0
            if score > max_score:
                max_score = score
                candidato_cuerpo = m

    if candidato_cuerpo is None:
        # Si no se encuentra ninguna máscara candidata, devuelve una vacía
        best_mask = np.zeros((height, width), dtype=bool)
        return image, best_mask

    candidato_cuerpo = best_mask

    return image, best_mask

def segmentar_trilobite(image_path, masks):
    image, best_mask = filtrar_mascara_trilobite(image_path, masks)
    mostrar_mascara_trilobite(image, best_mask)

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

def mostrar_resultados(resultados, cols=3, mostrar_original=True):
    """
    Muestra los resultados en una grilla.
    
    :param resultados: Lista de diccionarios con imagen y máscara.
    :param cols: Número de ejemplos (fósiles) por fila.
    :param mostrar_original: Si es True, muestra la original a la izquierda de la máscara.
    """
    n = len(resultados)
    rows = (n // cols) + (1 if n % cols > 0 else 0)
    
    # Si mostramos original, la rejilla real tiene el doble de ancho
    grid_cols = cols * 2 if mostrar_original else cols
    
    # Ajustamos el tamaño de la figura (ancho, alto)
    # Si hay originales, hacemos la figura más ancha
    width_factor = 4 if mostrar_original else 5
    plt.figure(figsize=(width_factor * grid_cols, 5 * rows))
    
    for i, res in enumerate(resultados):
        image = res['imagen']
        mask = res['mascara']
        clase = res['clase']
        nombre_archivo = os.path.basename(res['ruta'])
        
        # Preparar la superposición de máscara
        img_mask = np.zeros((mask.shape[0], mask.shape[1], 4))
        img_mask[mask] = [0.0, 1.0, 1.0, 0.4] # Cian transparente

        if mostrar_original:
            # --- LÓGICA PARA PARES (ORIGINAL | MÁSCARA) ---
            
            # Calculamos en qué fila y columna (del ejemplo) estamos
            r = i // cols
            c = i % cols
            
            # Calculamos índices de subplot (Matplotlib usa índice base 1)
            # Cada ejemplo ocupa 2 espacios. 
            idx_orig = (r * grid_cols) + (c * 2) + 1
            idx_mask = idx_orig + 1
            
            # 1. Plot Original
            plt.subplot(rows, grid_cols, idx_orig)
            plt.imshow(image)
            plt.title(f"{clase}\nOriginal", fontsize=9)
            plt.axis("off")
            
            # 2. Plot Máscara
            plt.subplot(rows, grid_cols, idx_mask)
            plt.imshow(image)
            plt.imshow(img_mask) # Superponer
            plt.title(f"{clase}\nSegmentada", fontsize=9)
            plt.axis("off")

        else:
            # --- LÓGICA SIMPLE (SOLO MÁSCARA) ---
            plt.subplot(rows, cols, i + 1)
            plt.imshow(image)
            plt.imshow(img_mask)
            plt.title(f"{clase}\n{nombre_archivo}", fontsize=10)
            plt.axis("off")
    
    plt.tight_layout()
    plt.show()