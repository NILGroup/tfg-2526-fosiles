"""
MÓDULO: Obtención de contornos
--------------------------------------------------------------
PROPÓSITO:
Transformar máscaras binarias crudas (segmentación de píxeles) en contornos 
vectoriales limpios. Este pipeline está optimizado para la extracción de formas 
orgánicas (como fósiles de trilobites) eliminando ruido y suavizando bordes.

FUNCIONAMIENTO:
El módulo encadena técnicas de visión computacional clásica para refinar la 
salida de modelos de Deep Learning. Utiliza operaciones morfológicas para la 
coherencia estructural y algoritmos de aproximación poligonal para la 
simplificación de vértices.

FLUJO DE TRABAJO:
1. Normalización: Convierte máscaras booleanas/float a formato uint8 (0-255).
2. Limpieza Morfológica: 
   - Opening: Elimina píxeles de ruido aislados en el fondo.
   - Closing: Rellena pequeños huecos internos para consolidar la forma.
3. Detección de Contornos: Implementa el algoritmo de Suzuki para hallar el 
   perímetro exterior (RETR_EXTERNAL) de forma eficiente.
4. Filtrado Espacial: Selecciona el contorno de mayor área, descartando 
   detecciones falsas o artefactos menores.
5. Suavizado (Douglas-Peucker): Reduce la cantidad de puntos del contorno para 
   eliminar el efecto "pixelado" y obtener una geometría más natural.
6. Visualización: Genera una comparativa entre la máscara original y el 
   resultado vectorial final.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

def ajustar_formato_mascara(mascara_binaria):
    """
    Convierte la máscara de salida de SAM a un formato compatible con OpenCV.

    Args:
        mascara_binaria (numpy.ndarray): Máscara original (puede ser bool, 0-1 float, o uint8).

    Returns:
        numpy.ndarray: Máscara en formato uint8 con rango 0-255.
    """
    mascara = mascara_binaria.astype(np.uint8) # Formato uint8
    if mascara.max() <= 1: # Si la máscara es 0 y 1, escalar a 0 y 255 para que OpenCV la lea
        mascara = mascara * 255
    return mascara

def limpieza_morfologica(mascara):
    """
    Aplica operaciones morfológicas para eliminar ruido y cerrar huecos en la detección.

    Args:
        mascara (numpy.ndarray): Máscara binaria (uint8).

    Returns:
        numpy.ndarray: Máscara procesada y limpia.
    """
    # Definir un kernel de 5x5. Afecta cuánto ruido se borra o cuánto hueco se rellena.
    kernel = np.ones((5,5), np.uint8)

    # 'Apertura' (Opening): Erosión seguida de Dilatación. 
    # Elimina ruido blanco pequeño (píxeles sueltos) en el fondo negro.
    mascara_limpia = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)

    # 'Cierre' (Closing): Dilatación seguida de Erosión.
    # Rellena agujeros negros dentro del fósil blanco (consolidar la forma).
    mascara_limpia = cv2.morphologyEx(mascara_limpia, cv2.MORPH_CLOSE, kernel)

    return mascara_limpia

def algoritmo_contorno(mascara):
    """
    Detecta los bordes en la máscara binaria usando el algoritmo de Suzuki.

    Args:
        mascara (numpy.ndarray): Máscara binaria limpia.

    Returns:
        list: Lista de contornos detectados (coordenadas de puntos).
    """
    # RETR_EXTERNAL: Solo nos interesa el contorno de fuera (perímetro), ignorando huecos internos.
    # CHAIN_APPROX_SIMPLE: Optimiza la memoria comprimiendo segmentos rectos 
    # (guarda solo los puntos extremos de una línea).
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contornos

def filtrar_contorno(contornos):
    """
    Selecciona el contorno más relevante basándose en el área.

    Args:
        contornos (list): Lista de contornos encontrados.

    Returns:
        numpy.ndarray: El contorno con mayor área (asumiendo que es el trilobite).
    """
    # Seleccionar el contorno más grande (asumimos que es el trilobite).
    # Esto filtra cualquier ruido residual que la morfología no haya eliminado.
    cnt = max(contornos, key=cv2.contourArea)
    return cnt

def suavizar_contorno(contorno):
    """
    Reduce el número de vértices del contorno para lograr una forma más orgánica y menos pixelada.

    Args:
        contorno (numpy.ndarray): Contorno original denso.

    Returns:
        numpy.ndarray: Contorno aproximado/suavizado.
    """
    # Algoritmo Douglas-Peucker para simplificación poligonal.
    # Epsilon determina la tolerancia: 0.2% del perímetro suele ser un buen balance para fósiles.
    epsilon = 0.002 * cv2.arcLength(contorno, True)
    contorno_suavizado = cv2.approxPolyDP(contorno, epsilon, True)
    return contorno_suavizado

def obtener_contorno(mascara):
    """
    Pipeline principal: Procesa la máscara cruda y devuelve el contorno vectorial final del trilobite.

    Args:
        mascara (numpy.ndarray): Máscara de entrada (output de SAM).

    Returns:
        numpy.ndarray or None: Coordenadas del contorno procesado o None si falla.
    """
    mascara = ajustar_formato_mascara(mascara)
    mascara_limpia = limpieza_morfologica(mascara)
    contornos = algoritmo_contorno(mascara_limpia)
    
    if not contornos:
        print("Error: No se encontraron contornos en la máscara.")
        return None
        
    contorno = filtrar_contorno(contornos)
    contorno_suavizado = suavizar_contorno(contorno)
    return contorno_suavizado

def mostrar_contorno(imagen, mascara, contorno):
    """
    Visualiza el resultado final comparando la máscara superpuesta con el contorno detectado.

    Args:
        imagen (numpy.ndarray): Imagen original (RGB o BGR).
        mascara (numpy.ndarray): Máscara booleana o de índices para colorear la segmentación.
        contorno (numpy.ndarray): Contorno final a dibujar.
    """
    # Hacemos una copia de la imagen original para no sobreescribirla
    imagen_con_contorno = imagen.copy()

    # Dibujar el contorno sobre la imagen original
    # Parámetros:
    # 1. Imagen destino (debe ser BGR o RGB)
    # 2. Lista de contornos ([contorno_trilobite])
    # 3. Índice del contorno (-1 para dibujar todos los de la lista)
    # 4. Color (B, G, R) -> (0, 255, 255) es Amarillo Cian (Cyan) en BGR
    # 5. Grosor de línea (ej. 3 píxeles)
    cv2.drawContours(imagen_con_contorno, [contorno], -1, (0, 255, 255), 3)

    # Mostrar resultados con Matplotlib
    plt.figure(figsize=(12, 6))
    
    # Subplot 1: Imagen Original + Máscara coloreada
    plt.subplot(1, 2, 1)
    plt.title("Máscara extraída con SAM")
    plt.imshow(imagen)
    # Crear una capa RGBA para la máscara
    img_mask = np.zeros((mascara.shape[0], mascara.shape[1], 4))
    # Asignar color cian con transparencia (alpha 0.4) donde la máscara es True
    img_mask[mascara] = [0.0, 0.8, 1.0, 0.4]  # color + transparencia
    plt.imshow(img_mask)
    plt.axis('off')

    # Subplot 2: Imagen Original + Contorno Vectorial
    plt.subplot(1, 2, 2)
    plt.title("Contorno")
    plt.imshow(imagen_con_contorno)
    plt.axis('off')
    
    plt.show()