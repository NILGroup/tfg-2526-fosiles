import matplotlib.pyplot as plt
import numpy as np

def visualizar_mascara(image, mask, draw_bbox=False, draw_prompt=False):
    """
    Muestra una máscara específica sobre la imagen original.
    Compatible con el output de SamAutomaticMaskGenerator (dict) o SamPredictor (np.array).
    
    :param image: Imagen original (NumPy array).
    :param mask: Máscara a mostrar (puede ser el diccionario de SAM o una matriz booleana).
    :param draw_bbox: Booleano para dibujar el cuadro delimitador (solo si mask es dict).
    :param draw_prompt: Booleano para dibujar el punto semilla (solo si mask es dict).
    """
    # Variables para dibujo opcional
    bbox_data = None
    prompt_point = None

    # Si 'mask' es el diccionario crudo de SAM, extraemos la matriz y metadatos
    if isinstance(mask, dict):
        bbox_data = mask.get('bbox') # [x, y, w, h]
        prompt_point = mask.get('point_coords')
        mask_array = mask['segmentation']
    else:
        mask_array = mask

    plt.figure(figsize=(14, 10))

    # ---- Subplot 1: Imagen original ----
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Imagen original")
    plt.axis("off")

    # ---- Subplot 2: Imagen con máscara superpuesta ----
    plt.subplot(1, 2, 2)
    plt.imshow(image)

    # Crear capa de color para la máscara (Cian con 40% de opacidad)
    img_mask = np.zeros((mask_array.shape[0], mask_array.shape[1], 4))
    img_mask[mask_array > 0] = [0.0, 0.8, 1.0, 0.4] 
    plt.imshow(img_mask)

    # Dibujar Bounding Box si se solicita y hay datos
    if draw_bbox and bbox_data is not None:
        x, y, w, h = bbox_data
        rect = plt.Rectangle((x, y), w, h, edgecolor='lightgreen', facecolor='none', lw=2, label='BBox')
        plt.gca().add_patch(rect)

    # Dibujar el punto del Prompt (Seed Point) si se solicita
    if draw_prompt and prompt_point is not None:
        # Tomamos el primer punto si hay varios
        pts = prompt_point[0] if isinstance(prompt_point[0], (list, np.ndarray)) else prompt_point
        plt.scatter(pts[0], pts[1], color='red', marker='*', s=200, label='Prompt Point', zorder=10)

    plt.title("Segmentación Resultante")
    plt.axis("off")
    plt.show()