"""
Módulo de Detección de Reglas (Ruler Detection) usando Segment Anything Model (SAM).

PROPÓSITO:
    Este módulo encapsula la lógica para detectar reglas en los bordes de imágenes utilizando
    el modelo SAM (Segment Anything Model)
    
FUNCIONAMIENTO:
    El algoritmo asume que la regla se encuentra en uno de los cuatro bordes de la imagen.
    1. Genera "cajas delimitadoras" (bounding boxes) en los márgenes superior, inferior, 
       izquierdo y derecho.
    2. Utiliza estas cajas como 'prompts' para el modelo SAM.
    3. Evalúa las máscaras resultantes basándose en la confianza del modelo (score) 
       y en la geometría del objeto (rectangularidad).
    4. Si la detección es pobre, intenta ampliar el área de búsqueda automáticamente.

FLUJO DE TRABAJO:
    1. Instanciar la clase pasando el predictor de SAM.
    2. Llamar al método `detectar(ruta_imagen)`.
    3. Obtener la máscara, el score y la imagen procesada.
"""

import numpy as np
import cv2
import torch
from segment_anything.build_sam import sam_model_registry
from segment_anything.predictor import SamPredictor
import os

from typing import Tuple, List, Optional, Union, Any

UMBRAL_RECTANGULARIDAD = 0.60
EXPANDIR_MARGEN = 400 # px

class DetectorRegla:
    """
    Clase para detectar reglas en imágenes arqueológicas/científicas usando SAM.
    """

    def __init__(
        self,
        checkpoint_path="models/sam_vit_h_4b8939.pth",
        model_type="vit_h",
        device=None,
        shared_model=None,
        shared_predictor=None
    ):
        """
        Inicializa el detector.

        :param checkpoint_path: Ruta a los pesos del modelo (por defecto 'sam_vit_h_4b8939.pth').
        :param model_type: Modelo a utilizar (por defecto 'vit_h').
        :param device: Indica si se va a ejecutar en cpu o gpu.
        """
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            # Apple Silicon: priorizar MPS frente a CPU cuando esté disponible.
            self.device = "mps"
        else:
            self.device = "cpu"
        self.checkpoint_path = checkpoint_path
        self.model_type = model_type

        # Permite reutilizar una instancia de SAM ya cargada para evitar doble inicialización
        self.model = shared_model
        if self.model is None:
            self._cargar_modelo()

        self.predictor = shared_predictor
        self._get_predictor()
        self.device = self.predictor.device

    # ---------------------------------------------------------
    # MÉTODOS PÚBLICOS
    # ---------------------------------------------------------

    def get_model(self):
        return self.model

    def detectar(
        self, 
        imagen_input: Union[str, np.ndarray], 
        margin_pixel: int = 100, 
        score_minimo: float = 0.95,
        auto_retry: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, float, bool, int]:
        """
        Método principal. Detecta la regla en la imagen proporcionada.

        Args:
            imagen_input (str | np.ndarray): Ruta de archivo o imagen en numpy (RGB).
            margin_pixel (int): Ancho inicial de las cajas de búsqueda en los bordes.
            score_minimo (float): Confianza mínima (0.0 - 1.0) para aceptar una detección.
            auto_retry (bool): Si es True, reintenta con cajas más grandes si la confianza es baja.

        Returns:
            Tuple: (imagen_original, mascara_binaria, score, exito_bool, margen_usado)
        """
        # 1. Preparar imagen
        image = self._cargar_imagen(imagen_input)
        h, w = image.shape[:2]

        # Configurar el predictor con la imagen actual
        self.predictor.set_image(image)

        # 2. Primer intento de detección
        current_margin = margin_pixel
        best_mask, best_score = self._ejecutar_inferencia(w, h, current_margin)

        #print(f"--> Intento 1 (Margen {current_margin}px): Score {best_score:.3f}")

        # 3. Lógica de reintento (Retry)
        if best_score < score_minimo and auto_retry:
            #print(f"    ... Score bajo (< {score_minimo}). Intentando ampliar búsqueda.")
            
            # Ampliamos el margen significativamente
            new_margin = current_margin + EXPANDIR_MARGEN
            
            # Verificamos no pasarnos del tamaño de la imagen
            if new_margin < min(h, w) // 2:
                mask_new, score_new = self._ejecutar_inferencia(w, h, new_margin)
                
                #print(f"--> Intento 2 (Margen {new_margin}px): Score {score_new:.3f}")

                # Si el nuevo intento es mejor, nos lo quedamos
                if score_new > best_score:
                    #print("    ... El segundo intento mejoró el resultado. Actualizando.")
                    best_mask = mask_new
                    best_score = score_new
                    current_margin = new_margin
                #else:
                    #print("    ... El segundo intento no mejoró. Manteniendo el primero.")

        # 4. Validación final (Rectangularidad y Score)
        es_valida = self._validar_resultado(best_mask, best_score, score_minimo)

        # Asegurar formato uint8 (0-255) para la máscara de salida
        final_mask = (best_mask * 255).astype(np.uint8) if best_mask.max() <= 1 else best_mask.astype(np.uint8)

        if not es_valida:
            print("ERROR: No se detectó una regla válida tras los intentos.")
            # Retornar máscara vacía en caso de fallo
            return image, np.zeros((h, w), dtype=np.uint8), best_score, False, current_margin

        print(f"ÉXITO: Regla detectada con score {best_score:.3f}")
        return image, final_mask, best_score, True, current_margin
    
    def visualizar_cajas(self, image: np.ndarray, margin_pixel: int = 100):
        """
        Método auxiliar para debug: Muestra dónde se están buscando las reglas.
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        image = self._cargar_imagen(image)
        h, w = image.shape[:2]
        boxes = self._definir_cajas(w, h, margin_pixel)
        
        plt.figure(figsize=(8, 8))
        plt.imshow(image)
        ax = plt.gca()
        for box in boxes:
            x_min, y_min, x_max, y_max = box
            rect = patches.Rectangle(
                (x_min, y_min), x_max - x_min, y_max - y_min,
                linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--'
            )
            ax.add_patch(rect)
        plt.title(f"Zonas de búsqueda (Margen: {margin_pixel}px)")
        plt.axis('off')
        plt.show()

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

        # Carga optimizada del checkpoint:
        # - map_location=cpu para evitar copias tempranas al dispositivo final.
        # - mmap=True + weights_only=True reduce tiempo de lectura y memoria pico.
        self.model = sam_model_registry[self.model_type](checkpoint=None)
        try:
            state_dict = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            # Compatibilidad defensiva si cambia la firma de torch.load.
            state_dict = torch.load(self.checkpoint_path, map_location="cpu")

        self.model.load_state_dict(state_dict)
        self.model.to(device=self.device)
        print(f"Modelo SAM ({self.model_type}) cargado en {self.device}.")

    def _get_predictor(self):
        """
        Devuelve una instancia de SamPredictor.
        """
        if self.predictor is None:
            self.predictor = SamPredictor(self.model)
        return self.predictor

    def _cargar_imagen(self, imagen_input: Union[str, np.ndarray]) -> np.ndarray:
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

    def _ejecutar_inferencia(self, w: int, h: int, margin: int) -> Tuple[np.ndarray, float]:
        """
        Genera cajas, las transforma y ejecuta la predicción SAM.
        """
        # 1. Definir cajas
        raw_boxes = self._definir_cajas(w, h, margin)
        
        # 2. Transformar cajas al espacio de SAM
        input_boxes_torch = torch.tensor(raw_boxes, device=self.device)
        transformed_boxes = self.predictor.transform.apply_boxes_torch(
            input_boxes_torch, (h, w)
        )

        # 3. Predecir
        masks, scores, _ = self.predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False, # Solo la mejor máscara por caja
        )

        # 4. Seleccionar la mejor de las 4 opciones
        return self._seleccionar_mejor_candidato(masks, scores)
    
    def _definir_cajas(self, w: int, h: int, margin: int) -> np.ndarray:
        """
        Crea las 4 cajas (arriba, abajo, izq, der).
        """
        return np.array([
            [0, 0, w, margin],       # Top
            [0, h - margin, w, h],   # Bottom
            [0, 0, margin, h],       # Left
            [w - margin, 0, w, h]    # Right
        ])

    def _seleccionar_mejor_candidato(self, masks: torch.Tensor, scores: torch.Tensor) -> Tuple[np.ndarray, float]:
        """
        Filtra los resultados de SAM y devuelve la máscara con mayor IOU.
        
        :param masks: Tiene forma (4, 1, H, W) -> 4 máscaras (una por borde).
        :param scores: Tiene forma (4, 1) -> Nivel de confianza de que hay un objeto.
        :returns best_mask: Máscara con mayor score.
        :returns best_score: Score de la mejor máscara.
        """
        best_idx = torch.argmax(scores)
        best_score = scores[best_idx].item()
        best_mask = masks[best_idx, 0].cpu().numpy() # Convertir a numpy
        return best_mask, best_score
    
    def _calcular_rectangularidad(self, mask: np.ndarray) -> Tuple[float, float]:
        """
        Calcula cómo de parecida es la máscara a un rectángulo perfecto.
        
        :returns rectangularity (float): 0.0 a 1.0 (1.0 es un rectángulo perfecto).
        :returns aspect_ratio (float): Relación ancho/alto del rectángulo rotado.
        """
        # Convertir bool/float a uint8 0-255 para OpenCV
        mask_u8 = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)
        
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return 0.0, 0.0

        # Seleccionar el contorno más grande
        cnt = max(contours, key=cv2.contourArea)

        # Área del objeto
        area_real = cv2.contourArea(cnt)
        
        if area_real == 0: return 0.0, 0.0

        # Rectángulo rotado ideal
        _, (w_rect, h_rect), _ = cv2.minAreaRect(cnt)
        area_ideal = w_rect * h_rect

        if area_ideal == 0: return 0.0, 0.0

        # Cálculo de la rectangularidad y la relación de aspecto
        rectangularidad = area_real / area_ideal
        aspect_ratio = max(w_rect, h_rect) / min(w_rect, h_rect) if min(w_rect, h_rect) > 0 else 0

        return rectangularidad, aspect_ratio
    
    def _validar_resultado(self, mask: np.ndarray, score: float, min_score: float) -> bool:
        """
        Aplica filtros de calidad (Score mínimo y Geometría rectangular).
        """
        # Filtro 1: Score
        if score < min_score:
            #print(f"    ... Rechazado por Score bajo ({score:.3f} < {min_score})")
            return False
        
        # Filtro 2: Rectangularidad
        rect_val, _ = self._calcular_rectangularidad(mask)
        if rect_val < UMBRAL_RECTANGULARIDAD:
            #print(f"    ... Rechazado por forma no rectangular ({rect_val:.2f})")
            return False
            
        return True
