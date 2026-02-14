"""
MÓDULO: Evaluación de la segmentación
-------------------------------------------------------------
PROPÓSITO:
Cuantificar la precisión del modelo SAM (Segment Anything Model) comparando sus 
predicciones contra las máscaras manuales (Ground Truth). Este módulo permite 
identificar errores de sobre-segmentación o falta de detección.

FUNCIONAMIENTO:
El núcleo del módulo es el cálculo del 'Intersection over Union' (IoU). Además, 
proporciona herramientas de depuración visual para distinguir entre aciertos y 
diferentes tipos de errores.

FLUJO DE TRABAJO:
1. Inferencia SAM: Orquesta la detección de la regla sobre las imágenes del dataset.
2. Cálculo de IoU: 
   - Calcula la Intersección (píxeles comunes).
   - Calcula la Unión (área total ocupada por ambas máscaras).
   - Retorna un ratio (0.0 a 1.0) donde 1.0 es una coincidencia perfecta.
3. Clasificación de Errores (Visualización):
   - TP (Verde): Áreas donde el modelo acertó.
   - FP (Rojo): "Sobra" (El modelo detectó algo que no es la regla).
   - FN (Azul): "Falta" (El modelo ignoró parte de la regla real).
4. Procesamiento por Lotes: Itera sobre todo el dataset usando 'tqdm' para 
   monitorizar el progreso y maneja excepciones para evitar paros críticos.
5. Reporte Estadístico: Genera un DataFrame de Pandas con los resultados 
   consolidados para su posterior análisis estadístico.
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import pandas as pd
import sys

directorio_actual = os.path.dirname(os.path.abspath(__file__))
directorio_padre = os.path.dirname(directorio_actual)
sys.path.append(directorio_padre)

from deteccion_regla import regla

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
        # Ambas máscaras están vacías
        # No existe una regla visible y el modelo lo detectó correctamente.
        return 1.0
        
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

def visualizar_superposicion(imagen_original, mask_gt, mask_pred, iou_score):
    """
    Muestra una comparativa visual side-by-side:
    - Izquierda: Imagen original limpia.
    - Derecha: Imagen original con las máscaras superpuestas semitransparentes.
    
    Colores:
    - Verde: Acierto (Intersección GT y SAM).
    - Rojo:  Fallo (SAM marcó donde no debía - Falso Positivo).
    - Azul:  Falta (SAM no marcó donde debía - Falso Negativo).
    """
    
    # 1. Asegurar que las máscaras sean booleanas
    gt = mask_gt > 0
    pred = mask_pred > 0
    
    # 2. Calcular las áreas lógicas
    tp = np.logical_and(gt, pred)  # Acierto
    fp = np.logical_and(pred, ~gt) # Sobra (Lo que dijo SAM pero no es)
    fn = np.logical_and(~pred, gt) # Falta (Lo que es real pero SAM no vio)

    h, w = imagen_original.shape[:2]

    # 3. Crear una capa RGBA (Red, Green, Blue, Alpha) vacía
    # Usamos floats entre 0 y 1 para matplotlib
    overlay = np.zeros((h, w, 4), dtype=np.float32)

    # 4. Asignar colores con transparencia (Alpha = 0.5 aprox)
    # Formato: [R, G, B, Alpha]
    
    # Verde para TP (Acierto) - Un poco más transparente para ver el fósil debajo
    overlay[tp] = [0.0, 1.0, 0.0, 0.4] 
    
    # Rojo para FP (Error del modelo) - Más opaco para resaltar el error
    overlay[fp] = [1.0, 0.0, 0.0, 0.6]
    
    # Azul para FN (Lo que se perdió)
    overlay[fn] = [0.0, 0.0, 1.0, 0.6]

    # --- PLOTTING ---
    fig, ax = plt.subplots(1, 2, figsize=(15, 8))
    
    # Subplot 1: Original
    ax[0].imshow(imagen_original)
    ax[0].set_title("Imagen Original")
    ax[0].axis('off')
    
    # Subplot 2: Superposición
    # Primero pintamos la imagen original
    ax[1].imshow(imagen_original)
    # Encima pintamos la capa de colores (Matplotlib gestiona la transparencia automáticamente)
    ax[1].imshow(overlay)
    
    ax[1].set_title(f"Evaluación Superpuesta - IoU: {iou_score:.4f}\nVerde: Acierto | Rojo: Sobra | Azul: Falta")
    ax[1].axis('off')

    plt.tight_layout()
    plt.show()

def evaluar_regla(gt_mask, sam_mask, visualizar=False):
    """
    Orquesta todo el proceso para una sola imagen.
    """
    
    # Asegurar que la máscara de SAM tenga el mismo tamaño
    if sam_mask.shape != gt_mask.shape:
        # Redimensionar si fuera necesario, aunque idealmente no debería
        sam_mask = cv2.resize(sam_mask.astype(np.uint8), (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        sam_mask = sam_mask.astype(np.uint8)

    # Calcular Métrica
    iou = calcular_iou(gt_mask, sam_mask)
    
    if visualizar:
        visualizar_comparacion(gt_mask, sam_mask, iou)
        
    return iou

def procesar_y_evaluar_dataset(dataset, predictor):
    """
    Itera sobre el dataset, genera las máscaras con SAM, calcula el IoU 
    y actualiza el dataset original.
    
    Args:
        dataset (list[dict]): Lista de diccionarios (tu dataset).
        ruta_modelo_sam (str): Ruta al checkpoint del modelo SAM (.pth).
        
    Returns:
        tuple: (dataset_actualizado, df_resultados)
               - dataset_actualizado: La lista original con los campos 'mask_sam' y 'IoU' llenos.
               - df_resultados: Un DataFrame de Pandas con las métricas (sin las máscaras) para análisis.
    """
    # 1. Definir directorio base (asumiendo que el script corre en 'src' y data está arriba)
    directorio_actual = os.getcwd()
    directorio_proyecto = os.path.dirname(directorio_actual)
    print(directorio_proyecto)

    # Usamos tqdm para mostrar una barra de progreso
    for i, item in enumerate(tqdm(dataset, desc="Evaluando imágenes")):
        
        try:
            # 2. Construcción robusta de la ruta
            ruta_relativa = item["ruta_imagen"]
            ruta_completa = os.path.abspath(os.path.join(directorio_proyecto, f"../{ruta_relativa}"))
            
            # ifbox_exist = os.path.exists(ruta_completa)
            # if not ifbox_exist:
            #     # Intento alternativo si la ruta base no era correcta
            #     ruta_completa = os.path.abspath(os.path.join(directorio_actual, ruta_relativa))

            # 3. Inferencia con SAM
            img_original, mask_sam, best_score, is_valid, margen = regla.detectar_regla(ruta_completa, predictor)

            # 4. Evaluación (Cálculo de IoU)
            mask_gt = item["mask_gt"]
            iou_resultado = evaluar_regla(mask_gt, mask_sam, visualizar=False)

            # 5. Actualizar el Dataset (Diccionario)
            item["mask_sam"] = mask_sam
            item["IoU"] = iou_resultado
            item["score_sam"] = best_score
            item["margen_usado"] = margen

        except Exception as e:
            print(f"\nError procesando {item.get('nombre_archivo', 'desconocido')}: {e}")
            item["mask_sam"] = None
            item["IoU"] = 0.0

    print("\nProcesamiento completado.")

    # 6. Crear DataFrame de REPORTING (sin las máscaras)
    # Extraemos solo las columnas de texto y números
    datos_reporte = []
    for item in dataset:
        datos_reporte.append({
            "nombre_archivo": item.get("nombre_archivo"),
            "especie": item.get("especie"),
            "IoU": item.get("IoU"),
            "score_sam": item.get("score_sam"),
            "margen": item.get("margen_usado")
        })
    
    df_resultados = pd.DataFrame(datos_reporte)
    
    return dataset, df_resultados
