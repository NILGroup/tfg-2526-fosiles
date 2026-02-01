"""
EXTRACCIÓN DE LOS METADATOS CONTENIDOS EN LOS NOMBRES DE LOS ARCHIVOS JPG

Los nombres de archivo de las imágenes siguen una convención estandarizada para codificar 
metadatos clave directamente en el título. La estructura general del nombre (excluyendo 
la extensión .jpg, .png, etc.) se basa en la separación por guiones (-):

Estructura General: [Excavación y Profundidad]-[Número de Trilobite]-[Número de Foto].jpg

1. Segmento inicial (excavación y profundidad):
   - `excavacion`: Corresponde a la letra o letras iniciales (q, qx, qw, qm, etc.) y actúa 
     como un código de ubicación o serie.
   - `profundidad`: Es la secuencia de caracteres que sigue al código de excavación (hasta 
     el primer guión), la cual suele contener una cifra que indica la profundidad o nivel específico.

2. Segundo segmento (número de trilobite):
   - El segundo elemento después del primer guion (-) es el identificador único del espécimen, 
     denominado `num_trilobite`.

3. Tercer segmento opcional (número de foto):
   - El tercer elemento, si está presente, es el `num_foto` y se utiliza para diferenciar 
     múltiples tomas del mismo espécimen (`num_trilobite`). Si este segmento no existe en 
     el nombre del archivo, se asume un valor nulo.
"""
import os
import pandas as pd
import numpy as np
import re

def main():
    directorio_base = os.path.dirname(os.path.abspath(__file__))
    RUTA_CARPETA_DATA = os.path.abspath(os.path.join(directorio_base, '..', '..', 'data'))
    RUTA_CSV_SALIDA = os.path.join(directorio_base, 'metadatos_fosiles.csv')

    if not os.path.exists(RUTA_CARPETA_DATA):
        print(f"Error: No existe la carpeta {RUTA_CARPETA_DATA}")
        return

    datos = []

    for root, dirs, files in os.walk(RUTA_CARPETA_DATA):
        for nombre_archivo in files:
            if nombre_archivo.lower().endswith(('.png', '.jpg', '.jpeg')):
                # --- MEJORA 1: Identificar especie correctamente ---
                # Obtenemos la ruta relativa desde 'data/'
                rel_path = os.path.relpath(root, RUTA_CARPETA_DATA)
                # La primera carpeta en la ruta relativa es la especie
                especie = rel_path.split(os.sep)[0]
                
                # Si el archivo está suelto en 'data/', rel_path será '.'
                if especie == '.': 
                    especie = "Desconocida"

                ruta_completa = os.path.join(root, nombre_archivo)
                nombre_base = os.path.splitext(nombre_archivo)[0]
                
                # --- MEJORA 2: Split robusto ---
                partes = nombre_base.split('-')
                
                # Inicializar variables por defecto
                exc_prof, num_trilobite, num_foto = np.nan, np.nan, np.nan
                
                # Asignación según lo que exista
                if len(partes) >= 1: exc_prof = partes[0]
                if len(partes) >= 2: num_trilobite = partes[1]
                if len(partes) >= 3: num_foto = partes[2]

                # --- MEJORA 3: Regex más específico ---
                # Separa letras iniciales de los números siguientes
                match = re.match(r'^([a-zA-Z]+)(.*)$', str(exc_prof))
                if match:
                    excavacion = match.group(1)
                    profundidad = match.group(2)
                else:
                    excavacion, profundidad = exc_prof, np.nan

                datos.append({
                    'nombre_archivo': nombre_archivo,
                    'especie': especie,
                    'excavacion': excavacion,
                    'profundidad': profundidad,
                    'num_trilobite': num_trilobite,
                    'num_foto': num_foto if num_foto else "1", # Asumir 1 si no hay
                    'ruta_completa': ruta_completa
                })

    df = pd.DataFrame(datos)
    
    # Limpieza final: convertir a string y quitar posibles espacios
    for col in ['excavacion', 'profundidad', 'num_trilobite']:
        df[col] = df[col].astype(str).str.strip()

    df.to_csv(RUTA_CSV_SALIDA, index=False)
    print(f"Procesadas {len(df)} imágenes. CSV guardado en: {RUTA_CSV_SALIDA}")

if __name__ == "__main__":
    main()