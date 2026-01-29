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
    best_score = scores[best_idx]
    best_mask = masks[best_idx, 0].cpu().numpy()
    return best_mask, best_score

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
        margin_pixel += 300
        edge_boxes = definir_cajas(w, h, margin_pixel)

        # Transformar cajas al formato que espera el modelo
        input_boxes = torch.tensor(edge_boxes, device=predictor.device)
        transformed_boxes = predictor.transform.apply_boxes_torch(input_boxes, image.shape[:2])

        masks, scores = predecir_mascaras_regla(predictor, transformed_boxes)
        best_mask, best_score = seleccionar_mejor_mascara(masks, scores)

    return image, best_mask, best_score, margin_pixel
