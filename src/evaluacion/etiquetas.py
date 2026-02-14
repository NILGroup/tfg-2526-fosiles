"""
MÓDULO: Procesador de etiquetas (Label Studio)
-------------------------------------------------------------------------
PROPÓSITO:
Vincular las anotaciones (polígonos) exportadas desde Label Studio con las 
imágenes originales y sus metadatos maestros. Resuelve el problema de los 
nombres de archivo alterados por la plataforma y genera máscaras binarias 
de "Ground Truth" (GT) para validar modelos de segmentación.

FUNCIONAMIENTO:
La clase utiliza un diccionario de búsqueda basado en una CLAVE COMPUESTA 
(Especie + Nombre) para garantizar que, incluso si dos imágenes se llaman igual 
en carpetas distintas, se asocie la etiqueta correcta. Además, convierte 
coordenadas porcentuales en máscaras de píxeles reales.

FLUJO DE TRABAJO:
1. Inicialización: Carga el CSV maestro y normaliza los nombres para anticipar 
   los cambios de caracteres que realiza Label Studio (ej. borrar '[', ']', '@').
2. Parsing de JSON: Extrae el ID y la especie incrustados en los nombres de 
   archivo exportados por la herramienta de etiquetado.
3. Conversión de Polígonos: Transforma los puntos del polígono (0-100%) a una 
   máscara binaria NumPy (uint8) utilizando las dimensiones originales de la imagen.
4. Sincronización: Busca el registro correspondiente en el diccionario maestro 
   para recuperar rutas absolutas y metadatos adicionales.
5. Gestión de Vacíos: Si una imagen no fue etiquetada (regla no visible), genera 
   una máscara negra automática basada en las dimensiones del disco.
6. Consolidación: Devuelve una lista de registros listos para el pipeline de 
   evaluación (IoU, métricas de SAM, etc.).
"""
import os
import json
import glob
import cv2
import numpy as np
import pandas as pd

class ProcesadorEtiquetas:
    def __init__(self, directorio_jsons, ruta_csv_metadatos):
        """
        Inicializa el procesador de etiquetas.
        
        Args:
            directorio_jsons (str): Ruta a la carpeta con los .json de Label Studio.
            ruta_csv_metadatos (str): Ruta al .csv maestro con rutas y metadatos.
        """
        self.directorio_jsons = directorio_jsons
        self.ruta_csv_metadatos = ruta_csv_metadatos
        
        # Cargar metadatos para búsqueda rápida
        self.mapa_metadatos = self._crear_diccionario_busqueda()
        
        # Aquí almacenaremos la lista de diccionarios
        self.datos_procesados = []

    def _normalizar_nombre_ls(self, nombre):
            """
            Elimina caracteres conflictivos que Label Studio suele borrar o sustituir.
            Adapta esta lista si descubres que LS borra más cosas (como paréntesis).
            """
            # Reemplazamos por vacío '' los caracteres que LS elimina
            for char in ['[', ']', '@']:
                nombre = nombre.replace(char, '')
            return nombre

    def _crear_diccionario_busqueda(self):
        """
        Crea un diccionario donde la clave es una TUPLA: (especie, nombre_archivo)
        Esto resuelve el problema de duplicados de nombre.
        """
        try:
            df = pd.read_csv(self.ruta_csv_metadatos)
            
            # Limpiamos espacios en blanco por si acaso
            df['especie'] = df['especie'].astype(str).str.strip()
            df['nombre_archivo'] = df['nombre_archivo'].astype(str).str.strip()
            
            mapa = {}
            for _, row in df.iterrows():
                especie = row['especie']
                nombre_original = row['nombre_archivo']

                nombre_clave = self._normalizar_nombre_ls(nombre_original)
                
                # Usamos una lista de columnas en set_index para crear un MultiIndex
                mapa[(especie, nombre_clave)] = row.to_dict()
            
            print(f"Diccionario maestro creado con {len(mapa)} entradas únicas (Especie + Nombre).")
            return mapa
        except Exception as e:
            raise RuntimeError(f"Error al leer CSV metadatos: {e}")

    def _extraer_info_nombre(self, path_label_studio):
        """
        Parsea el nombre del archivo de Label Studio.
        
        Entrada LS: "15-duyunaspis-q521232.jpg" (Original era q52-[123]@2.jpg)
        Salida: ("duyunaspis", "q521232.jpg") -> Esta será la clave de búsqueda.
        """
        # decodificar URL por si acaso (ej: %20 -> espacio)
        from urllib.parse import unquote
        nombre_base = unquote(os.path.basename(path_label_studio))
        
        # 1. Eliminar el prefijo ID de Label Studio
        if '-' in nombre_base:
            # Separamos en el primer guion: "15", "duyunaspis-resto.jpg"
            resto = nombre_base.split('-', 1)[1]
        else:
            resto = nombre_base

        # 2. Separar Especie y Nombre
        # Buscamos el formato "especie-nombre_limpio.jpg"
        if '-' in resto:
            especie, nombre_ls = resto.split('-', 1)
            
            # Aseguramos que el nombre extraído también pase por normalización 
            # (aunque ya debería venir limpio, es doble seguridad)
            nombre_final = self._normalizar_nombre_ls(nombre_ls)
            
            return especie, nombre_final
        else:
            return None, self._normalizar_nombre_ls(resto)

    def _convertir_a_ruta_relativa(self, ruta_absoluta):
        """
        Transforma '/home/.../data/especie/foto.jpg' en 'data/especie/foto.jpg'.
        Busca el segmento '/data/' y corta desde ahí.
        """
        if '/data/' in ruta_absoluta:
            # Split devuelve ['/home/...', 'especie/foto.jpg']
            # Reconstruimos añadiendo 'data/' al principio
            parte_final = ruta_absoluta.split('/data/')[-1]
            return os.path.join('data', parte_final)
        
        # Si no encuentra '/data/', devuelve la ruta tal cual o maneja el error
        return ruta_absoluta

    def poly_to_mask(self, label_data):
        """
        Convierte polígonos de Label Studio a máscara binaria (NumPy).

        Args:
        label_data: El objeto del json.
        image_shape: Tupla (H, W) necesaria si no hay etiquetas en el JSON (no hay regla visible).
        """
        try:
            # Lógica para extraer datos según estructura de Label Studio
            if isinstance(label_data, dict) and 'label' in label_data:
                first_label = label_data['label'][0]
            elif isinstance(label_data, list):
                first_label = label_data[0]['label'][0]
            else:
                return None # Estructura desconocida

            w = first_label['original_width']
            h = first_label['original_height']
            points_pct = first_label['points'] 
        except (KeyError, IndexError, TypeError):
            return None

        # Crear máscara negra
        mask = np.zeros((h, w), dtype=np.uint8)

        # Convertir % a píxeles
        points_px = []
        for x_pct, y_pct in points_pct:
            px_x = int((x_pct / 100.0) * w)
            px_y = int((y_pct / 100.0) * h)
            points_px.append([px_x, px_y])
        
        pts_array = np.array(points_px, np.int32)
        pts_array = pts_array.reshape((-1, 1, 2))

        # Rellenar polígono (valor 1)
        cv2.fillPoly(mask, [pts_array], color=1)
        
        return mask
    
    def _macara_vacia(self, ruta_abs, nombre_real):
        if os.path.exists(ruta_abs):
            # Leemos la imagen solo para obtener dimensiones (flags=IMREAD_UNCHANGED es rápido)
            # Ojo: cv2.imread devuelve (H, W, C)
            img_temp = cv2.imread(ruta_abs) 
            if img_temp is not None:
                h, w = img_temp.shape[:2]
                mask_gt = np.zeros((h, w), dtype=np.uint8)
                print(f"Info: Imagen sin etiquetas {nombre_real}. Creada máscara vacía ({w}x{h}).")
                return mask_gt
            else:
                print(f"Error: No se pudo leer imagen en disco: {ruta_abs}")
                return None
        else:
            print(f"Error: Ruta no encontrada para backup de dimensiones: {ruta_abs}")
            return None

    def procesar_etiquetas(self):
        """
        Procesa los JSONs y busca por (especie, nombre).
        """
        patron = os.path.join(self.directorio_jsons, '*.json')
        archivos = glob.glob(patron)
        
        print(f"Procesando {len(archivos)} archivos JSON...")
        self.datos_procesados = []

        for json_file in archivos:
            with open(json_file, 'r') as f:
                contenido = json.load(f)
            
            items = contenido if isinstance(contenido, list) else [contenido]

            for item in items:
                # 1. Obtener nombre crudo (con ID y especie pegados)
                path_ls = item.get('image', '')
                
                # 2. Desglosar nombre
                especie_detectada, nombre_archivo_real = self._extraer_info_nombre(path_ls)
                
                if not especie_detectada:
                    print(f"Formato incorrecto en LS (falta separador especie-nombre): {path_ls}")
                    continue

                # 3. Búsqueda en el Diccionario Maestro usando TUPLA (clave compuesta)
                # Buscamos: ('duyunaspis', 'q52-228-a.jpg')
                meta = self.mapa_metadatos.get((especie_detectada, nombre_archivo_real))
                
                if not meta:
                    print(f"No encontrado en CSV: Especie='{especie_detectada}' | Archivo='{nombre_archivo_real}'")
                    continue

                # 4. Ruta Relativa
                ruta_abs = meta['ruta_completa']
                ruta_rel = self._convertir_a_ruta_relativa(ruta_abs)
                
                # 5. Generar Máscara GT
                mask_gt = self.poly_to_mask(item) # None si la etiqueta es vacía

                if mask_gt is None:
                    mask_gt = self._macara_vacia(ruta_abs, nombre_archivo_real)
                    if mask_gt is None:
                        continue

                # 6. Guardar
                registro = {
                    "nombre_archivo": nombre_archivo_real,
                    "especie": especie_detectada,
                    "ruta_imagen": ruta_rel,
                    "mask_gt": mask_gt,
                    "mask_sam": None, 
                    "IoU": None
                }
                
                self.datos_procesados.append(registro)
        
        print(f"Total imágenes procesadas correctamente: {len(self.datos_procesados)}")
        return self.datos_procesados
