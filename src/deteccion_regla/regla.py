import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
from segmentacion import sam

def definir_cajas(w, h, margin_pixel=100):
    """
    Define las cajas que se usarán como prompt del modelo SAM para
    detectar la regla en una imagen.
    
    :param w: Ancho de la imagen (píxeles).
    :param h: Alto de la imagen (píxeles).
    :param margin_pixel: Ancho de cada caja delimitadora (píxeles).
    :returns edge_boxes: 4 cajas delimitadoras con formato [x_min, y_min, x_max, y_max]
    """
    edge_boxes = np.array([
        [0, 0, w, margin_pixel],       # Borde Superior
        [0, h - margin_pixel, w, h],   # Borde Inferior
        [0, 0, margin_pixel, h],       # Borde Izquierdo
        [w - margin_pixel, 0, w, h]    # Borde Derecho
    ])
    return edge_boxes

def mostrar_cajas(image, edge_boxes):
    """
    Dibuja cajas delimitadoras sobre una imagen.
    Args:
        image: La imagen numpy (H, W, C).
        boxes: Array numpy de forma (N, 4) con formato [x_min, y_min, x_max, y_max].
    """
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    ax = plt.gca() # Obtener el eje actual

    for box in edge_boxes:
        x_min, y_min, x_max, y_max = box
        width = x_max - x_min
        height = y_max - y_min

        # Crear un rectángulo de Matplotlib
        # Requiere (coordenada_esquina_inferior_izquierda), ancho, alto
        rect = patches.Rectangle(
            (x_min, y_min),
            width,
            height,
            linewidth=3,        # Grosor de la línea
            edgecolor='lightgreen',    # Color del borde (rojo para que resalte)
            facecolor='none',   # Relleno transparente
            linestyle='--'      # Línea punteada para estilo
        )
        # Añadir el rectángulo al gráfico
        ax.add_patch(rect)

    plt.title(f"Cajas delimitadoras")
    plt.axis('off') # Ocultar ejes para verlo más limpio
    plt.show()

def predecir_mascaras_regla(predictor, edge_boxes):
    """
    Se predicen máscaras para las 4 cajas simultáneamente.
    
    :param predictor: Instancia de SamPredictor.
    :param edge_boxes: Cajas delimitadoras con el formato adecuado.
    :returns masks: Tiene forma (4, 1, H, W) -> 4 máscaras (una por borde).
    :returns scores: Tiene forma (4, 1) -> Nivel de confianza de que hay un objeto.
    """
    masks, scores, logits = predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=edge_boxes,
        multimask_output=False, # Solo la mejor máscara por caja
    )
    return masks, scores

def seleccionar_mejor_mascara(masks, scores):
    """
    Selecciona la máscara con mayor score de las 4 propuestas.
    
    :param masks: Tiene forma (4, 1, H, W) -> 4 máscaras (una por borde).
    :param scores: Tiene forma (4, 1) -> Nivel de confianza de que hay un objeto.
    :returns best_mask: Máscara con mayor score.
    :returns best_score: Score de la mejor máscara.
    """
    best_idx = torch.argmax(scores)
    best_score = scores[best_idx].item()
    best_mask = masks[best_idx, 0].cpu().numpy()
    return best_mask, best_score

def calcular_rectangularidad(mask):
    """
    Calcula cómo de rectangular es un objeto binario (rectangularidad).

    :returns rectangularity (float): 0.0 a 1.0 (1.0 es un rectángulo perfecto).
    :returns aspect_ratio (float): Relación ancho/alto del rectángulo rotado.
    """
    # Asegurar formato uint8
    mask_uint8 = mask.astype(np.uint8)
    
    # Encontrar contornos
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return 0.0, 0.0

    # Nos quedamos con el contorno más grande (por si hay ruido)
    cnt = max(contours, key=cv2.contourArea)
    
    # 1. Área real del objeto (máscara)
    area_mask = cv2.contourArea(cnt)
    
    if area_mask == 0:
        return 0.0, 0.0

    # 2. Rectángulo Rotado de Área Mínima
    # Devuelve ((center_x, center_y), (width, height), angle)
    rect = cv2.minAreaRect(cnt)
    (x, y), (w, h), angle = rect
    
    area_rect = w * h
    
    if area_rect == 0:
        return 0.0, 0.0

    # 3. Cálculo de Rectangularidad
    # Si es una regla, el área de la máscara y del rectángulo deben ser casi iguales
    rectangularity = area_mask / area_rect
    
    # Aspect Ratio: Las reglas suelen ser alargadas
    # Evitamos división por cero
    aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0

    return rectangularity, aspect_ratio

def es_regla_valida(best_mask, best_score, score_minimo, umbral_rectangularidad=0.70):
    # Check A: Score final aceptable
    if best_score < score_minimo:
        print(f"ALERTA: No se detectó una regla válida. Score (<{score_minimo}): {best_score:.3f}")
        return False
    
    # Check B: Rectangularidad
    if isinstance(best_mask, torch.Tensor):
        best_mask = best_mask.cpu().numpy()
    
    rect_score, aspect_ratio = calcular_rectangularidad(best_mask)
    
    print(f"Análisis Geométrico -> Rectangularidad: {rect_score:.2f} | Alargamiento: {aspect_ratio:.1f}")

    # Condición 1: Debe parecerse a un rectángulo (Umbral tipico 0.7 - 0.9)
    # Condición 2: Debe ser mínimamente alargado (Una regla no es un cuadrado perfecto 1:1)
    if rect_score < umbral_rectangularidad:
        print(f"ALERTA: El objeto detectado no es rectangular (Rectangularidad (<{umbral_rectangularidad}): {rect_score:.2f}). Se descarta.")
        return False
    
    return True

def detectar_regla(ruta_imagen, predictor, margin_pixel = 100, score_minimo = 0.95):
    """
    Función principal que, a partir de una imagen, detecta la regla de forma automática
    usando SamPredictor con 4 cajas delimitadoras como prompt. Cada una de las cajas corresponde a uno
    de los márgenes de la imagen.
    
    :param ruta_imagen: Ruta de la imagen.
    :param predictor: Instancia de SamPredictor.
    :param margin_pixel: Ancho de cada caja delimitadora (píxeles).
    :param score_minimo: Umbral de score. Por debajo, se reintenta con un mayor valor de margun_pixel.
    """
    # Cargar la imagen del fósil
    image = cv2.imread(ruta_imagen)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, _ = image.shape

    # Configurar el predictor con la imagen
    predictor.set_image(image)

    # Definimos las cajas delimitadoras
    edge_boxes = definir_cajas(w, h, margin_pixel)
    
    # Transformar cajas al formato que espera el modelo
    input_boxes = torch.tensor(edge_boxes, device=predictor.device)
    transformed_boxes = predictor.transform.apply_boxes_torch(input_boxes, image.shape[:2])

    masks, scores = predecir_mascaras_regla(predictor, transformed_boxes)
    best_mask, best_score = seleccionar_mejor_mascara(masks, scores)

    # Si el score no supera el umbral mínimo, se vuelve a predecir con cajas de mayor tamaño
    # Añade robustez a la función si la regla ocupa mucho espacio en la imagen
    if best_score < score_minimo:
        print(f"Confianza baja ({best_score:.3f}). Ampliando búsqueda...")
        margin_pixel_new = margin_pixel + 300

        # Evitar que la caja sea más grande que la imagen
        if margin_pixel_new < min(h, w) // 2:
            # Redefinimos las cajas delimitadoras
            edge_boxes_new = definir_cajas(w, h, margin_pixel_new)

            # Transformar cajas al formato que espera el modelo
            input_boxes_new = torch.tensor(edge_boxes_new, device=predictor.device)
            transformed_boxes_new = predictor.transform.apply_boxes_torch(input_boxes_new, image.shape[:2])

            masks_new, scores_new = predecir_mascaras_regla(predictor, transformed_boxes_new)
            best_mask_new, best_score_new = seleccionar_mejor_mascara(masks_new, scores_new)

            # Solo nos quedamos con el nuevo intento si mejoró el resultado
            if best_score_new > best_score:
                best_mask = best_mask_new
                best_score = best_score_new
                margin_pixel = margin_pixel_new

    if es_regla_valida(best_mask, best_score, score_minimo):
        return image, best_mask, best_score, True, margin_pixel
    else:
        print("ERROR - Regla no detectada con la confianza suficiente.")
        return image, best_mask, best_score, False, margin_pixel
