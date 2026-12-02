"""
Módulo de Segmentación de Trilobites con Segment Anything Model (SAM).

PROPÓSITO:
    Este módulo implementa una herramienta especializada para el procesamiento de imágenes 
    paleontológicas, específicamente fósiles de trilobites. Su objetivo principal es 
    automatizar la separación del fósil respecto al fondo (matriz rocosa) y analizar 
    sus estructuras internas (segmentación semántica no supervisada).

FUNCIONAMIENTO:
    La clase `TrilobiteSegmenter` actúa como un "wrapper" de alto nivel sobre SAM. 
    No solo ejecuta la inferencia del modelo, sino que aplica lógica de post-procesamiento 
    basada en heurísticas geométricas para filtrar ruido y mejorar la precisión biológica:
    - Carga perezosa (Lazy Loading) del modelo para optimizar recursos.
    - Filtrado por centralidad, tamaño relativo y solidez del objeto.
    - Sistema de votación ponderada para elegir la mejor máscara basándose en la 
      coherencia geométrica (evitar formas cóncavas irreales o bordes cortados).
    - Clasificación de detalles en niveles "Macro" (lóbulos, pigidio, tórax) y 
      "Micro" (detalles finos, granulación).

FLUJO DE TRABAJO TÍPICO:
    1. Inicialización:
       instancia = TrilobiteSegmenter(checkpoint_path="ruta/al/modelo.pth")

    2. Estrategia A - Detección Automática (Discovery):
       - `generar_mascaras_automaticas()`: SAM escanea toda la imagen.
       - `aislar_trilobite()`: Selecciona el fósil principal y descarta el fondo.
       - `segmentar_detalles()`: Analiza la jerarquía interna del fósil encontrado.

    3. Estrategia B - Segmentación Guiada (Prompting):
       - `segmentar_por_caja()`: El usuario o un algoritmo externo sugiere una caja (bbox).
       - `seleccionar_mejor_mascara_ponderada()`: El sistema evalúa las 3 propuestas de SAM
         y elige la más "sólida" y centrada.

    4. Visualización:
       - Utilizar `visualizar()` o `visualizar_detalles()` para renderizar los resultados.

NOTA: para instalar la librería segment_anything, recomendamos seguir las intrucciones de 
instalación de su repositorio de GitHub: https://github.com/facebookresearch/segment-anything
"""

from segment_anything import sam_model_registry
from segment_anything import SamAutomaticMaskGenerator, SamPredictor
import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

from typing import Union

class TrilobiteSegmenter:
    """
    Clase para la segmentación de fósiles de trilobites utilizando Segment Anything Model (SAM).
    """

    def __init__(self, checkpoint_path="../../models/sam_vit_h_4b8939.pth", model_type="vit_h", device=None, shared_model=None):
        """
        Inicializa el segmentador.

        :param checkpoint_path: Ruta a los pesos del modelo (por defecto 'models/sam_vit_h_4b8939.pth').
        :param model_type: Modelo a utilizar (por defecto 'vit_h').
        :param device: Indica si se va a ejecutar en cpu o gpu.
        """
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            # Apple Silicon: usar backend Metal Performance Shaders (MPS) cuando esté disponible.
            self.device = "mps"
        else:
            self.device = "cpu"
        self.checkpoint_path = checkpoint_path
        self.model_type = model_type
        
        # Atributos perezosos (Lazy loading) - solo se inicializan si se usan
        self.model = shared_model
        if self.model is None:
            self._cargar_modelo()
        self.mask_generator = None
        self.predictor = None

        # Atributos de la imagen para evitar recalcular embeddings
        self._last_image_shape = None
        self._last_image_mean = None
        
    # ---------------------------------------------------------
    # MÉTODOS PÚBLICOS
    # ---------------------------------------------------------

    def get_model(self):
        return self.model

    # --- Métodos Principales - SAM Generator ---
    
    def generar_mascaras_automaticas(self, image_path, **kwargs):
        """
        Genera máscaras de forma automática sobre una imagen con el `SamAutomaticMaskGenerator`.
        
        :param image_path: Ruta de la imagen.
        :param **kwargs: Parámetros opcionales para personalizar el valor de los hiperparámetros de SAM.
        :returns masks: Lista de diccionarios con las máscaras generadas.
        """
        mask_generator = self._get_mask_generator(**kwargs)
        try:
            # Cargar imagen
            image = self._cargar_imagen(image_path)

            # Generar máscaras
            print("Generando máscaras automáticas...")
            masks = mask_generator.generate(image) # genera las máscaras con SAM
            print(f"Se han generado {len(masks)} máscaras totales.")

            return masks
        except Exception as e:
            print(f"Error procesando {image_path}: {e}")
            return None
        
    def aislar_trilobite(self, masks, image_path, image=None):
        """
        A partir de todas las máscaras generadas, filtra la más precisa para
        delimitar el fósil de trilobite completo por tamaño y posición dentro de la imagen.
        
        :param image_path: Ruta de la imagen.
        :param masks: Máscaras generadas (list of dict).
        :returns image: Imagen.
        :returns best_mask: Mejor máscara encontrada.
        """

        # Cargar imagen: prioriza la imagen ya cargada si se proporciona
        if image is not None:
            image = self._cargar_imagen(image)
        else:
            image = self._cargar_imagen(image_path)

        # --- LÓGICA DE FILTRADO ---
        height, width, _ = image.shape
        area_total = height * width
        center_point = np.array([width/2, height/2])

        candidato_cuerpo = None
        max_score = -1

        for m in masks:
            mask_area = m['area']
            x, y, bw, bh = m['bbox']

            # Descartar si la máscara toca los bordes de la imagen (con un margen de 2px)
            if (x <= 2) or (y <= 2) or ((x + bw) >= width - 2) or ((y + bh) >= height - 2):
                continue # Se salta esta iteración

            # Heurística: máscaras grandes y centradas

            # Calcula la distancia del centro de la máscara al centro de la imagen
            box_center = np.array([x + bw/2, y + bh/2])
            dist_to_center = np.linalg.norm(box_center - center_point)

            # El trilobite debe ocupar una parte significativa pero no toda la imagen
            if (area_total * 0.20) < mask_area < (area_total * 0.70):
                score = mask_area / (dist_to_center + 1) # +1 para evitar div/0
                if score > max_score:
                    max_score = score
                    candidato_cuerpo = m

        # Si no se encuentra ninguna máscara candidata, devuelve una vacía
        if candidato_cuerpo is None:
            best_mask = np.zeros((height, width), dtype=bool)
            return image, best_mask

        best_mask = candidato_cuerpo
        return image, best_mask
    
    def segmentar_detalles(self, image, masks, best_mask=None):
        """
        Separa las máscaras internas en macro y micro estructuras.
        
        :param image: Imagen.
        :param masks: Máscaras generadas por SAM.
        :param best_mask: Opcional. Mejor máscara encontrada para aislar el trilobite.
        """
        # --- PASO 1: Aislar el CUERPO ---
        if best_mask is None:
            _, candidato_cuerpo = self.aislar_trilobite(masks, None, image)
        else:
            candidato_cuerpo = best_mask

        # Si no hay cuerpo válido, no se pueden extraer detalles internos
        if not isinstance(candidato_cuerpo, dict):
            return [], []
        if 'area' not in candidato_cuerpo or 'segmentation' not in candidato_cuerpo:
            return [], []
        
        # --- PASO 2: Segmentos internos ---
        area_cuerpo = candidato_cuerpo['area']
        mask_cuerpo_bits = candidato_cuerpo['segmentation'] 

        segmentos_macro = []
        segmentos_micro = []

        umbral_size = 0.035 * area_cuerpo # > 3.5%
        
        for ann in masks:
            if ann is candidato_cuerpo: 
                continue

            # Filtro por tamaño relativo al cuerpo
            if ann['area'] < (area_cuerpo * 0.001) or ann['area'] > (area_cuerpo * 0.95):
                continue

            # Verificamos qué porcentaje del segmento cae dentro del cuerpo
            
            # Intersección: píxeles donde ambos son True
            intersection = np.logical_and(ann['segmentation'], mask_cuerpo_bits)
            intersection_area = np.sum(intersection)
            
            # Ratio de coincidencia: (Intersección / Área del segmento)
            # Si es 1.0, está totalmente dentro. Si es 0.0, está totalmente fuera.
            ratio_dentro = intersection_area / ann['area']
            
            if ratio_dentro > 0.90: # Se permite cierto margen de error en bordes
                if ann['area'] > umbral_size:
                    segmentos_macro.append(ann)
                else:
                    segmentos_micro.append(ann)

        return segmentos_macro, segmentos_micro
    
    # --- Métodos Principales - SAM Predictor ---

    def seleccionar_mejor_mascara(self, masks):
        """
        De las máscaras generadas por Sam Predictor, selecciona la mejor basado en una serie de métricas.
        
        :param masks: NumPy Arrat de las máscaras generadas con shape (N, H, W). N es el número de máscaras generadas.
        """
        best_idx = 0
        max_solidity = -float('inf')
        solidity_values = []
        
        for i, mask in enumerate(masks):
            # Convertir máscara a formato OpenCV (uint8)
            mask_uint8 = (mask.astype(np.uint8)) * 255

            # Cálculo del contorno
            contornos, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contornos:
                continue
            cnt = max(contornos, key=cv2.contourArea)
            
            # --- MÉTRICA: SOLIDEZ ---
            area = cv2.contourArea(cnt)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            solidity_values.append(solidity)
            
            if solidity > max_solidity:
                max_solidity = solidity
                best_idx = i
                
        return masks[best_idx], max_solidity, best_idx, solidity_values
    
    def seleccionar_mejor_mascara_ponderada(self, masks, scores, box):
        """
        Sistema de votación ponderada para elegir la mejor máscara.
        Combina: Confianza SAM + Solidez + Penalización de Bordes + Centrado.
        """
        x1, y1, x2, y2 = map(int, box)
        h_img, w_img = masks[0].shape
        
        # Ajuste de seguridad para coordenadas
        x1, x2 = max(0, x1), min(w_img, x2)
        y1, y2 = max(0, y1), min(h_img, y2)

        # Dimensiones de la caja
        box_w = x2 - x1
        box_h = y2 - y1
        box_center = np.array([x1 + box_w/2, y1 + box_h/2])
        box_area = box_w * box_h
        
        best_idx = 0
        max_combined_score = -float('inf')

        #print(f"\n--- Análisis Multicriterio ---")

        for i, mask in enumerate(masks):
            # 1. SCORE SAM
            sam_score = scores[i]

            # 2. SOLIDEZ
            mask_uint8 = (mask.astype(np.uint8)) * 255
            solidity = self._calcular_solidez(mask_uint8)

            # 3. PENALIZACIÓN DE BORDE
            # Recortamos la máscara a la caja
            crop = mask[y1:y2, x1:x2]
            if crop.size == 0: continue
            
            # Sumamos los píxeles en los 4 bordes del recorte
            pixels_on_edge = (np.sum(crop[0, :]) + np.sum(crop[-1, :]) + 
                              np.sum(crop[:, 0]) + np.sum(crop[:, -1]))
            
            # Perímetro total de la caja
            box_perimeter = 2 * (box_w + box_h)
            
            # Ratio: % del perímetro de la caja que está tocando la máscara
            edge_ratio = pixels_on_edge / box_perimeter if box_perimeter > 0 else 0
            
            # Penalización exponencial: si toca poco no pasa nada, si toca mucho se penaliza fuerte
            edge_penalty = edge_ratio ** 0.5  # Raíz cuadrada para ser sensible a toques pequeños

            # 4. PENALIZACIÓN POR DESCENTRADO
            # Calculamos el centro de masa de la máscara
            M = cv2.moments(mask_uint8)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                mask_center = np.array([cX, cY])
                
                # Distancia normalizada respecto al tamaño de la caja
                dist = np.linalg.norm(mask_center - box_center)
                diag_box = np.linalg.norm([box_w, box_h])
                center_penalty = dist / (diag_box / 2) # 0.0 si está en el centro, 1.0 si está en la esquina
            else:
                center_penalty = 1.0

            # --- FÓRMULA PONDERADA ---
            # Ajustados empíricamente para trilobites:
            # - SAM Score: 15% (Importante pero no ciego)
            # - Solidez: 15% (Importante para forma biológica)
            # - Borde: 60% (Si toca el borde, se penaliza)
            # - Centro: 10% (Preferencia por máscaras centradas)
            
            final_score = (sam_score * 0.15) + \
                          (solidity * 0.15) - \
                          (edge_penalty * 0.60) - \
                          (center_penalty * 0.10)

            # print(f"M{i} | SAM: {sam_score:.2f} | Solidez: {solidity:.2f} | "
            #       f"Borde: {edge_ratio:.2%} (Penal: {edge_penalty*1.5:.2f}) | "
            #       f"TOTAL: {final_score:.3f}")

            if final_score > max_combined_score:
                max_combined_score = final_score
                best_idx = i

        return masks[best_idx], max_combined_score

    def segmentar_por_caja(self, image_path, box=None):
        """
        Usa un box prompt como input de SAM. Se devuelven 3 máscaras.

        :param image_path: Ruta de la imagen o imagen en formato array.
        :param box: Opcional. Input box.
        :returns image: Imagen.
        :returns masks: NumPy Arrat de las máscaras generadas con shape (3, H, W).
        :returns box: Caja usada como prompt.
        :returns scores: Score asociado a cada máscara generada.
        """
        # Cargar imagen
        image = self._cargar_imagen(image_path)
        h_orig, w_orig, _ = image.shape

        # Cargar SamPredictor
        predictor = self._get_predictor()
        predictor.set_image(image)

        if box is None:
            # Definimos una caja (bbox) que cubra la parte central de la imagen
            cx, cy = w_orig // 2, h_orig // 2 # Calcula el centro de la imagen
            scale_w, scale_h = 0.65, 0.8 # Tamaño de la caja basado en porcentajes
            bw, bh = w_orig * scale_w, h_orig * scale_h # Ancho y alto de la caja
            box = np.array([cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2], dtype=np.float32)
        else:
            # MPS no soporta float64: normalizamos siempre prompts geométricos a float32.
            box = np.asarray(box, dtype=np.float32)
        
        # Genera máscaras acordes al input dado
        masks, scores, logits = predictor.predict(
            box=box[None, :], # SAM espera la caja con una dimensión extra (1, 4)
            multimask_output=True # Se devuelven 3 máscaras
        )

        return image, masks, box, scores
    
    def segmentar_por_punto(self, image_input, point=None, point_label=1):
        """
        Usa un point prompt (un punto x,y) como input de SAM. Se devuelve 1 máscara.

        :param image_input: Ruta de la imagen o imagen en formato array.
        :param point: Opcional. Tupla o lista con las coordenadas (x,y) del input point.
        :param point_label: Etiqueta del prompt de SAM (1=positivo/foreground, 0=negativo/background).
        :returns image: Imagen.
        :returns masks: NumPy Array de las máscaras generadas con shape (1, H, W).
        :returns point: Punto usado como prompt.
        :returns scores: Score asociado a cada máscara generada.
        """
        if point is None:
            image_tmp = self._cargar_imagen(image_input)
            h_orig, w_orig, _ = image_tmp.shape
            cx, cy = w_orig // 2, h_orig // 2
            point = (cx, cy)

        image, mask, score = self.segmentar_por_prompts(
            image_input,
            positivos=[point] if int(point_label) == 1 else [],
            negativos=[point] if int(point_label) == 0 else [],
            multimask_output=False,
        )

        return image, mask, point, score

    def segmentar_por_prompts(self, image_input, positivos=None, negativos=None, mask_input=None, multimask_output=False):
        """
        Segmenta con múltiples prompts por punto (positivos y negativos).

        :param image_input: Ruta de la imagen o imagen en formato array.
        :param positivos: Lista opcional de puntos positivos [(x, y), ...].
        :param negativos: Lista opcional de puntos negativos [(x, y), ...].
        :param mask_input: Máscara previa para refinar (binaria HxW o logits 1x256x256).
        :param multimask_output: Si True, SAM devuelve 3 máscaras y se elige la de mayor score.
        :returns image: Imagen RGB.
        :returns best_mask: Máscara seleccionada.
        :returns best_score: Score de la máscara seleccionada.
        """
        positivos = positivos or []
        negativos = negativos or []

        if not positivos and not negativos and mask_input is None:
            raise ValueError("Debes proporcionar al menos un prompt positivo/negativo o una máscara previa")

        # Cargar imagen
        image = self._cargar_imagen(image_input)

        # Cargar SamPredictor
        predictor = self._get_predictor()

        # Solo se recalculan embeddings si cambió la imagen
        current_mean = image.mean()
        if self._last_image_shape != image.shape or self._last_image_mean != current_mean:
            predictor.set_image(image)
            self._last_image_shape = image.shape
            self._last_image_mean = current_mean

        # Preparar los prompts para SAM
        point_coords_list = []
        point_labels_list = []

        for p in positivos:
            point_coords_list.append([float(p[0]), float(p[1])])
            point_labels_list.append(1)

        for p in negativos:
            point_coords_list.append([float(p[0]), float(p[1])])
            point_labels_list.append(0)

        point_coords = np.asarray(point_coords_list, dtype=np.float32) if point_coords_list else None
        point_labels = np.asarray(point_labels_list, dtype=np.int32) if point_labels_list else None

        sam_mask_input = self._normalizar_mask_input(mask_input) if mask_input is not None else None

        # Genera máscara/s acorde a los prompts
        masks, scores, logits = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            mask_input=sam_mask_input,
            multimask_output=multimask_output,
        )

        # Con multimask_output=True SAM devuelve 3 candidatas: elegir la de mayor score
        if masks.ndim == 3:
            best_idx = int(np.argmax(scores))
            best_mask = masks[best_idx]
            best_score = float(scores[best_idx])
        else:
            best_mask = masks
            best_score = float(scores[0]) if np.ndim(scores) > 0 else float(scores)

        return image, best_mask, best_score

    # ---------------------------------------------------------
    # MÉTODOS INTERNOS (Privados)
    # ---------------------------------------------------------

    def _cargar_modelo(self):
        """
        Carga el modelo SAM a partir de los pesos que deben haber sido
        previemente descargados y lo mueve al dispositivo configurado.
        """
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"No se encontró el checkpoint en {self.checkpoint_path}. "
                                    "Descárgalo con: wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")
        
        self.model = sam_model_registry[self.model_type](checkpoint=self.checkpoint_path)
        self.model.to(device=self.device)

    def _get_mask_generator(self, **kwargs):
        """
        Devuelve una instancia de SamAutomaticMaskGenerator.
        
        :param kwargs: Parámetros opcionales para configurar el generador.
        """
        if self.mask_generator is None:
            self.mask_generator = SamAutomaticMaskGenerator(self.model, **kwargs)
        return self.mask_generator

    def _get_predictor(self):
        """
        Devuelve una instancia de SamPredictor.
        """
        if self.predictor is None:
            self.predictor = SamPredictor(self.model)
        return self.predictor

    @staticmethod
    def _cargar_imagen(imagen_input: Union[str, np.ndarray]) -> np.ndarray:
        """
        Carga y normaliza la imagen a RGB.
        """
        if isinstance(imagen_input, str):
            img = cv2.imread(imagen_input)
            if img is None:
                raise FileNotFoundError(f"No se pudo leer la imagen: {imagen_input}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(imagen_input, np.ndarray):
            return imagen_input
        else:
            raise TypeError("La entrada debe ser una ruta (str) o un array numpy.")

    @staticmethod
    def _calcular_solidez(mask_uint8):
        """
        Calcula la solidez de una máscara binaria.

        La solidez es la proporción de píxeles en el contorno del objeto respecto a los 
        píxeles en su envolvente convexa (Convex Hull). Es una medida de la 'densidad' 
        geométrica del objeto. Valores bajos indican formas cóncavas, con huecos o con ruido excesivo.

        Args:
            mask_uint8 (np.ndarray): Máscara binaria en formato uint8 (valores 0 y 255).

        Returns:
            float: Valor de solidez entre 0.0 y 1.0. Si no hay contornos, devuelve 0.0.
        """
        contornos, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        solidity = 0
        if contornos:
            cnt = max(contornos, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
        return solidity
    
    @staticmethod
    def _normalizar_mask_input(mask_input: np.ndarray) -> np.ndarray:
        """Normaliza la máscara previa al formato que espera SAM (1x256x256, float32)."""
        arr = np.asarray(mask_input)

        # Si ya viene con forma de logits de SAM, solo asegurar tipo.
        if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1] == 256 and arr.shape[2] == 256:
            return arr.astype(np.float32)

        if arr.ndim == 3:
            # Si es RGB/BGR, usar un canal para binarizar.
            arr = arr[..., 0]

        # Convertir máscara binaria HxW a logits low-res para SAM.
        arr_bin = (arr > 0).astype(np.float32)
        arr_256 = cv2.resize(arr_bin, (256, 256), interpolation=cv2.INTER_NEAREST)
        logits = (arr_256 * 20.0) - 10.0
        return logits[None, :, :].astype(np.float32)
    
    # --- Visualización ---

    @staticmethod
    def visualizar(image, masks, box=None, title="Resultado de Segmentación"):
        """
        Visualizador de máscaras superpuestas sobre la imagen. 
        - Si 'masks' es una lista: muestra todas las máscaras.
        - Si 'masks' es una sola máscara: la resalta y muestra box/prompt si existen.

        :param image: Imagen.
        :param masks: Máscaras generadas por SAM.
        :param box: Opcional. Bounding box de la máscara.
        :param title: Opcional. Título del gráfico.
        """
        fig, axs = plt.subplots(1, 2, figsize=(14, 10))

        axs[0].imshow(image)
        axs[0].set_title("Imagen Original")
        axs[0].axis("off")

        axs[1].imshow(image)
        h, w = image.shape[:2]

        # Caso A: Lista de múltiples máscaras (Automatic Mask Generator)
        if isinstance(masks, list):
            if len(masks) > 0:
                sorted_anns = sorted(masks, key=(lambda x: x['area']), reverse=True)
                img_overlay = np.zeros((image.shape[0], image.shape[1], 4))
                for ann in sorted_anns:
                    m = ann['segmentation']
                    color = np.concatenate([np.random.random(3), [0.35]])
                    img_overlay[m] = color
                axs[1].imshow(img_overlay)

        # Caso B: Una sola máscara (Predictor o filtro)
        else:
            # Extraer matriz si es un diccionario
            mask_array = masks['segmentation'] if isinstance(masks, dict) else masks
            img_overlay = np.zeros((image.shape[0], image.shape[1], 4))
            img_overlay[mask_array] = [0.0, 0.8, 1.0, 0.5] # Cyan
            axs[1].imshow(img_overlay)

            # Dibujar Box si se proporciona
            if box is not None:
                x1, y1, x2, y2 = box
                rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, edgecolor='lime', facecolor='none', lw=2)
                axs[1].add_patch(rect)
            elif isinstance(masks, dict) and 'bbox' in masks:
                x, y, w, h = masks['bbox']
                rect = plt.Rectangle((x, y), w, h, edgecolor='lime', facecolor='none', lw=2)
                axs[1].add_patch(rect)

        plt.title(title)
        plt.axis("off")
        plt.show()

    @staticmethod
    def _overlay_masks(ax, anns):
        """
        Superpone una lista de máscaras sobre la imagen.
        
        :param ax: Ax de la figura.
        :param anns: Lista de máscaras.
        """
        if not anns: return
        sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
        img = np.zeros((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
        for ann in sorted_anns:
            m = ann['segmentation']
            color = np.concatenate([np.random.random(3), [0.5]])
            img[m] = color
        ax.imshow(img)

    @staticmethod
    def _get_ghost_mask(mask_dict):
        """
        Devuelve una "máscara fantasma" para mejorar la visualización de las máscaras.
        
        :param mask_dict: Máscara en formato diccioanrio.
        """
        m = mask_dict['segmentation']
        ghost = np.zeros((m.shape[0], m.shape[1], 4))
        ghost[m] = [1, 1, 1, 0.15]
        return ghost

    @staticmethod
    def visualizar_detalles(image, cuerpo, macro, micro):
        """Visualiza 4 paneles: la imagen original, el segmento que aisla el trilobite,
        los segmentos macro y los segmentos micro.
        Utiliza este método para visualizar los resultados de la función `segmentar_detalles`.
        
        :param image: Imagen.
        :param cuerpo: Máscara que aisla el trilobite completo.
        :param macro: Lista de máscaras macro.
        :param micro: Lista de máscaras micro.
        """
        fig, axs = plt.subplots(1, 4, figsize=(24, 6))
        
        # 1. Original
        axs[0].imshow(image)
        axs[0].set_title("1. Muestra Original")
        
        # 2. Cuerpo
        axs[1].imshow(image)
        if cuerpo:
            TrilobiteSegmenter._overlay_masks(axs[1], [cuerpo])
        axs[1].set_title("2. Aislamiento Fósil")

        # 3. Macro
        axs[2].imshow(image)
        if cuerpo: # Fondo fantasma
            axs[2].imshow(TrilobiteSegmenter._get_ghost_mask(cuerpo))
        TrilobiteSegmenter._overlay_masks(axs[2], macro)
        axs[2].set_title("3. Macro-regiones")

        # 4. Micro
        axs[3].imshow(image)
        if cuerpo:
            axs[3].imshow(TrilobiteSegmenter._get_ghost_mask(cuerpo))
        TrilobiteSegmenter._overlay_masks(axs[3], micro)
        axs[3].set_title("4. Detalles Finos")

        for ax in axs: ax.axis('off')
        plt.tight_layout()
        plt.show()
