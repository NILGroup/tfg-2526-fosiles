import json
import numpy as np
import cv2
import matplotlib.pyplot as plt

def leer_json_labelstudio(ruta_json):
    """
    Carga el archivo JSON. Soporta tanto un archivo con un solo objeto
    como una lista de objetos (formato estándar de exportación).
    """
    with open(ruta_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
     
    return data

def labelstudio_poly_to_mask(label_data):
    """
    Convierte la anotación de polígono de Label Studio a una máscara binaria numpy.
    
    Args:
        label_data (dict): El diccionario que contiene la info de 'label', 
                           'original_width', 'original_height' y 'points'.
    
    Returns:
        np.array: Máscara binaria (0 y 1) de tamaño (Height, Width).
    """
    # 1. Extraer dimensiones originales de la imagen
    try:
        first_label = label_data[0]['label'][0]
        w = first_label['original_width']
        h = first_label['original_height']
        points_pct = first_label['points'] # Puntos en porcentaje
    except (KeyError, IndexError):
        raise ValueError("El formato del JSON no coincide con la estructura esperada.")

    # 2. Crear lona vacía (negra)
    mask = np.zeros((h, w), dtype=np.uint8)

    # 3. Convertir coordenadas de porcentaje (0-100) a píxeles absolutos
    points_px = []
    for x_pct, y_pct in points_pct:
        px_x = int((x_pct / 100.0) * w)
        px_y = int((y_pct / 100.0) * h)
        points_px.append([px_x, px_y])
    
    pts_array = np.array(points_px, np.int32)
    pts_array = pts_array.reshape((-1, 1, 2))

    # 4. Dibujar el polígono relleno (Color 1)
    cv2.fillPoly(mask, [pts_array], color=1)
    
    return mask

def calcular_iou(mask_gt, mask_pred):
    """
    Calcula el Intersection over Union (IoU) entre dos máscaras binarias.
    
    Args:
        mask_gt (np.array): Máscara Ground Truth (Manual).
        mask_pred (np.array): Máscara Predicha (SAM).
    
    Returns:
        float: Valor IoU entre 0.0 y 1.0.
    """
    # Asegurar que sean booleanos o binarios 0/1
    gt = mask_gt > 0
    pred = mask_pred > 0
    
    # Intersección: Píxeles donde AMBOS son True
    intersection = np.logical_and(gt, pred).sum()
    
    # Unión: Píxeles donde CUALQUIERA es True
    union = np.logical_or(gt, pred).sum()
    
    if union == 0:
        return 0.0
        
    iou = intersection / union
    return iou

def visualizar_comparacion(mask_gt, mask_pred, iou_score):
    """
    Genera una imagen visual de la comparación.
    Verde: Acierto (Intersección).
    Rojo: Fallo (SAM marcó donde no debía).
    Azul: Falta (SAM no marcó donde debía).
    """
    h, w = mask_gt.shape
    # Crear imagen RGB vacía
    comp_image = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Definir colores
    # GT (Manual) lo pondremos en el canal AZUL
    # Predicción (SAM) la pondremos en el canal ROJO
    # Donde se solapen (Rojo + Azul) se verá MAGENTA/VIOLETA oscurecido, 
    # pero para hacerlo más claro:
    
    gt = mask_gt > 0
    pred = mask_pred > 0
    
    # TP (True Positive - Acierto): Ambos True -> Verde
    tp = np.logical_and(gt, pred)
    comp_image[tp] = [0, 255, 0] 
    
    # FP (False Positive - Exceso): Pred True, GT False -> Rojo
    fp = np.logical_and(pred, ~gt)
    comp_image[fp] = [255, 0, 0]
    
    # FN (False Negative - Defecto): Pred False, GT True -> Azul
    fn = np.logical_and(~pred, gt)
    comp_image[fn] = [0, 0, 255]

    plt.figure(figsize=(10, 5))
    plt.imshow(comp_image)
    plt.title(f"Evaluación Visual - IoU: {iou_score:.4f}\nVerde: Acierto | Rojo: Sobra | Azul: Falta")
    plt.axis('off')
    plt.show()

def evaluar_caso(json_data, sam_mask, visualizar=False):
    """
    Orquesta todo el proceso para una sola imagen.
    """
    # 1. Generar GT
    gt_mask = labelstudio_poly_to_mask(json_data)
    
    # 2. Asegurar que la máscara de SAM tenga el mismo tamaño
    # (A veces SAM devuelve bool, convertimos a uint8)
    if sam_mask.shape != gt_mask.shape:
        # Redimensionar si fuera necesario, aunque idealmente no debería
        sam_mask = cv2.resize(sam_mask.astype(np.uint8), (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        sam_mask = sam_mask.astype(np.uint8)

    # 3. Calcular Métrica
    iou = calcular_iou(gt_mask, sam_mask)
    
    if visualizar:
        visualizar_comparacion(gt_mask, sam_mask, iou)
        
    return iou