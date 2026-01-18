from segment_anything import sam_model_registry
from segment_anything import SamAutomaticMaskGenerator, SamPredictor
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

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

def cargar_mask_generator(sam_model, mask_generator=None):
    """Inicializa el mask generator."""
    if mask_generator is None:
        return SamAutomaticMaskGenerator(sam_model)
    else:
        return mask_generator

def generar_mascaras(image_path, sam_model, mask_generator=None):
    """
    Genera máscaras de forma automática sobre una imagen con el `SamAutomaticMaskGenerator`.
    
    :param image_path: Ruta de la imagen
    :param sam_model: Modelo SAM
    :param predmask_generatorictor: Instancia de SamAutomaticMaskGenerator (opcional)
    :returns masks: Todas las máscaras generadas
    """
    mask_generator = cargar_mask_generator(sam_model, mask_generator)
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
    
def filtrar_mascara_trilobite(image_path, masks, image = None):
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
    if image is None:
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

        # Si la máscara toca los bordes de la imagen (con un margen de 2px), se descarta
        toca_borde = (x <= 2) or (y <= 2) or ((x + w) >= width - 2) or ((y + h) >= height - 2)
        if toca_borde:
            continue # Saltamos esta iteración

        # Calcula la distancia del centro de la máscara al centro de la imagen
        box_center_x = bbox[0] + bbox[2]/2
        box_center_y = bbox[1] + bbox[3]/2
        dist_to_center = np.linalg.norm(np.array([box_center_x, box_center_y]) - center_point)

        # Heurística: máscaras grandes y centradas
        # El trilobite debe ocupar entre el 20% y el 70% de la imagen completa
        if (area_total * 0.20) < mask_area < (area_total * 0.70):
            score = mask_area / (dist_to_center + 1) # +1 para evitar div/0
            if score > max_score:
                max_score = score
                candidato_cuerpo = m

    if candidato_cuerpo is None:
        # Si no se encuentra ninguna máscara candidata, devuelve una vacía
        best_mask = np.zeros((height, width), dtype=bool)
        return image, best_mask

    best_mask = candidato_cuerpo
    return image, best_mask

def mostrar_mascara(image, mask, draw_bbox=False, draw_prompt=False):
    """
    Muestra una máscara sobre la imagen original.
    
    :param image: Imagen original
    :param mask: Máscara a mostrar (puede ser np.array o dict)
    :param draw_bbox: Dibujar el bounding box.
    :param draw prompt: Dibujar el punto que corresponde al prompt de la máscara.
    """
    # Si 'mask' es un diccionario (el output crudo de SAM), extraemos la matriz
    if isinstance(mask, dict):
        x, y, w, h = mask['bbox']
        prompt = mask['point_coords']
        mask = mask['segmentation']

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

    # 2. Pintar el Bbox
    if draw_bbox:
        rect = plt.Rectangle((x, y), w, h, edgecolor='lightgreen', facecolor='none', lw=2, label='BBox Resultante')
        plt.gca().add_patch(rect)

    # 3. Pintar el PROMPT
    if draw_prompt:
        pts = prompt[0] # Sacamos el primer punto
        plt.scatter(pts[0], pts[1], color='red', marker='*', s=200, label='Prompt (Seed Point)', zorder=10)

    plt.title("Máscara")
    plt.axis("off")

    plt.show()

def show_anns(anns):
    """
    Dibuja las máscaras sobre la imagen actual en el gráfico activo de Matplotlib.

    Toma la lista de máscaras, las ordena por tamaño (de mayor a menor) para evitar que las 
    pequeñas queden ocultas, y asigna un color aleatorio con transparencia a cada segmentación.
    
    :param anns: Lista de diccionarios devuelta por SAM. Cada diccionario debe contener 
                 las claves 'segmentation' (array booleano o binario) y 'area'.
    """
    if len(anns) == 0:
        return
    
    # Ordenar por área descendente para pintar las grandes primero y que las pequeñas se vean encima
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)

    ax = plt.gca()
    ax.set_autoscale_on(False)

    # Crear una imagen RGBA vacía (transparente) del tamaño de la máscara
    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:,:,3] = 0 # Canal Alpha a 0 (totalmente transparente)

    for ann in sorted_anns:
        m = ann['segmentation']
        # Generar color aleatorio RGB + Alpha fijo de 0.35
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
        
    ax.imshow(img)

def mostrar_mascaras_totales(image, masks):
    """
    Genera una visualización comparativa lado a lado: la imagen original vs. la imagen 
    con todas las máscaras detectadas superpuestas.

    :param image: Imagen original.
    :param masks: Lista completa de máscaras generadas por `SamAutomaticMaskGenerator`.
    """
    plt.figure(figsize=(14, 10))

    # ---- Subplot 1: imagen original ----
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Imagen original")
    plt.axis("off")

    # ---- Subplot 2: imagen con máscaras ----
    plt.subplot(1, 2, 2)
    plt.imshow(image)
    show_anns(masks) # Llama a la función auxiliar para pintar los colores
    plt.title("Máscaras encontradas")
    plt.axis("off") # (Opcional) Recomendado quitar ejes para limpiar la vista

    plt.show()

def filtrar_mascaras(image, masks, best_mask = None):
    
    # --- PASO 1: Detectar el CUERPO (Holotipo) ---
    if best_mask is not None:
        candidato_cuerpo = best_mask
    else:
        image, best_mask = filtrar_mascara_trilobite(None, masks, image)
    
    h, w, _ = image.shape

    # --- PASO 2: Segmentos internos ---
    x_c, y_c, w_c, h_c = candidato_cuerpo['bbox']
    area_cuerpo = candidato_cuerpo['area']
    mask_cuerpo_bits = candidato_cuerpo['segmentation'] 

    segmentos_grandes = []
    segmentos_pequenios = []

    tolerancia = 2 # píxeles
    umbral_size = 0.035 * area_cuerpo # > 3.5%
    
    for ann in masks:
        if ann is candidato_cuerpo: 
            continue
        
        bx, by, bw, bh = ann['bbox']
        b_area = ann['area']

        # Si es diminuta (<0.1%) o casi tan grande como el cuerpo (>95%), se descarta
        if ann['area'] < (area_cuerpo * 0.001) or ann['area'] > (area_cuerpo * 0.95):
            continue

        # Verificamos qué porcentaje del segmento cae dentro del cuerpo
        
        # Intersección: píxeles donde ambos son True
        intersection = np.logical_and(ann['segmentation'], mask_cuerpo_bits)
        intersection_area = np.sum(intersection)
        
        # Calculamos ratio de coincidencia: (Intersección / Área del segmento)
        # Si es 1.0, está totalmente dentro. Si es 0.0, está totalmente fuera.
        ratio_dentro = intersection_area / ann['area']
        
        es_interno = ratio_dentro > 0.90 # permitir margen de error en bordes
        if es_interno:
            if ann['area'] > umbral_size:
                segmentos_grandes.append(ann)
            else:
                segmentos_pequenios.append(ann)

    # --- PASO 3: Visualización de 4 Paneles ---
    plt.figure(figsize=(24, 6)) # Figura muy ancha

    # 1. Original
    plt.subplot(1, 4, 1)
    plt.imshow(image)
    plt.title("1. Muestra Original")
    plt.axis('off')

    # 2. Cuerpo
    plt.subplot(1, 4, 2)
    plt.imshow(image)
    show_anns([candidato_cuerpo]) 
    plt.title("2. Aislamiento del Fósil")
    plt.axis('off')

    # 3. Macro-estructuras
    plt.subplot(1, 4, 3)
    plt.imshow(image)
    # Dibujamos silueta fantasma del cuerpo para contexto
    img_ghost = np.zeros((h, w, 4))
    img_ghost[candidato_cuerpo['segmentation']] = [1, 1, 1, 0.15] # Blanco transparente
    plt.imshow(img_ghost)
    
    if segmentos_grandes:
        show_anns(segmentos_grandes)
    plt.title(f"3. Macro-regiones (>3.5%)")
    plt.axis('off')

    # 4. Micro-estructuras
    plt.subplot(1, 4, 4)
    plt.imshow(image)
    plt.imshow(img_ghost) # Contexto fantasma
    
    if segmentos_pequenios:
        show_anns(segmentos_pequenios)
    plt.title(f"4. Detalles Finos (<3.5%)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

def cargar_predictor(sam_model, sam_predictor=None):
    """Carga el predictor para prompts manuales."""
    if sam_predictor is None:
        return SamPredictor(sam_model)
    else:
        return sam_predictor

def generar_mascara_predictor(image_path, sam_model, predictor=None):
    """Usa un box prompt como input de SAM. Se generan máscaras dentro de ese
    box y se elige la de mayor área.

    :param image_path: Ruta de la imagen
    :param sam_model: Modelo SAM
    :param predictor: Instancia de SamPredictor (opcional)
    """

    predictor = cargar_predictor(sam_model, predictor)

    # 1. Cargar imagen
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h_orig, w_orig, _ = image.shape

    # Cálculo de los embeddings de la imagen
    predictor.set_image(image)

    # Definimos una caja (bbox) que cubra la mayor parte del centro.
    cx = w_orig // 2
    cy = h_orig // 2
    scale_w = 0.5
    scale_h = 0.8
    
    # Definimos el tamaño de la caja basándonos en los porcentajes
    # Si quieres que sea alargada, usa un scale_h mayor que scale_w
    box_w = w_orig * scale_w
    box_h = h_orig * scale_h
    
    # Calculamos las esquinas (Centro +/- mitad del tamaño)
    x1 = int(cx - (box_w / 2))
    y1 = int(cy - (box_h / 2))
    x2 = int(cx + (box_w / 2))
    y2 = int(cy + (box_h / 2))
    
    # Seguridad: Asegurar que la caja no se salga de la imagen
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w_orig, x2)
    y2 = min(h_orig, y2)

    input_box = np.array([x1, y1, x2, y2])
    
    # Predice máscaras acordes al input dado
    masks, scores, logits = predictor.predict(
        point_coords=None,    
        point_labels=None,
        box=input_box[None, :], # SAM espera la caja con una dimensión extra (1, 4)
        multimask_output=True # Se devuelven 3 máscaras
    )

    # Elegir la máscara con mayor score
    #best_idx = np.argmax(scores)

    # Elegir la máscara con mayor área
    areas = [np.sum(m) for m in masks]
    best_idx = np.argmax(areas)

    cuerpo_mask = masks[best_idx]

    return image, cuerpo_mask, input_box

def mostrar_mascara_predictor(image, mask, input_box):
    """
    Muestra una máscara obtenida con SamPredictor sobre la imagen original.
    
    :param image: Imagen original
    :param mask: Máscara a mostrar (puede ser np.array o dict)
    :param draw_bbox: Dibujar el bounding box.
    :param draw prompt: Dibujar el punto que corresponde al prompt de la máscara.
    """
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

    # 2. Pintar el Bbox
    if input_box is not None:
        x1, y1, x2, y2 = input_box
        width = x2 - x1
        height = y2 - y1
        rect = plt.Rectangle((x1, y1), width, height, edgecolor='lightgreen', facecolor='none', lw=2, label='BBox Resultante')
        plt.gca().add_patch(rect)

    plt.title("Máscara")
    plt.axis("off")

    plt.show()
