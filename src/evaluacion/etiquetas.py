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
            
            # Usamos una lista de columnas en set_index para crear un MultiIndex
            # El to_dict('index') creará claves tipo: ('duyunaspis', 'q52-228.jpg')
            mapa = df.set_index(['especie', 'nombre_archivo']).to_dict('index')
            
            print(f"Diccionario maestro creado con {len(mapa)} entradas únicas (Especie + Nombre).")
            return mapa
        except Exception as e:
            raise RuntimeError(f"Error al leer CSV metadatos: {e}")

    def _extraer_info_nombre(self, path_label_studio):
        """
        Parsea el nombre del archivo de Label Studio para extraer especie y nombre original.
        
        Formato esperado en Label Studio: "ID-especie-nombre_original.jpg"
        Ejemplo: "15-duyunaspis-foto1.jpg"
        """
        nombre_base = os.path.basename(path_label_studio)
        
        # 1. Eliminar el prefijo ID de Label Studio (si existe)
        # Buscamos el primer guion que separa el ID del resto
        if '-' in nombre_base:
            # Si el nombre es '15-duyunaspis-foto1.jpg', esto devuelve 'duyunaspis-foto1.jpg'
            # Asumimos que el ID es siempre numérico o lo primero antes del guion
            resto = nombre_base.split('-', 1)[1]
        else:
            resto = nombre_base

        # 2. Separar Especie y Nombre de Archivo
        # El formato que definiste es: "especie-nombre_original.jpg"
        if '-' in resto:
            especie, nombre_original = resto.split('-', 1)
            return especie, nombre_original
        else:
            # Si no hay guion, no podemos separar. Retornamos tal cual para intentar buscarlo (fallará probablemente)
            return None, resto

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

    def labelstudio_poly_to_mask(self, label_data):
        """
        Convierte polígonos de Label Studio a máscara binaria (NumPy).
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
                
                # 4. Generar Máscara GT
                mask_gt = self.labelstudio_poly_to_mask(item)
                if mask_gt is None:
                    continue

                # 5. Ruta Relativa
                ruta_abs = meta['ruta_completa']
                ruta_rel = self._convertir_a_ruta_relativa(ruta_abs)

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
