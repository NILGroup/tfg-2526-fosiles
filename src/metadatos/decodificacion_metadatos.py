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

def main():
    # --- CONFIGURACIÓN DE RUTAS ---
    # Obtener la ruta del directorio donde está este script
    directorio_base = os.path.dirname(os.path.abspath(__file__))
    
    # Ruta a la carpeta 'data'
    RUTA_CARPETA_DATA = os.path.join(directorio_base, 'data')
    
    # Ruta para guardar el CSV
    RUTA_CSV_SALIDA = os.path.join(directorio_base, 'metadatos_imagenes.csv')

    print(f"Buscando imágenes recursivamente en: {RUTA_CARPETA_DATA}")

    # Verificar que la carpeta data existe
    if not os.path.exists(RUTA_CARPETA_DATA):
        print(f"Error: No se encuentra la carpeta 'data' en {directorio_base}")
        return

    # --- 1. RECOLECCIÓN DE ARCHIVOS (RECURSIVA) ---
    datos_imagenes = []

    # os.walk recorre el árbol de directorios
    # root: la ruta de la carpeta actual que se está explorando
    # dirs: lista de subcarpetas en 'root'
    # files: lista de archivos en 'root'
    for root, dirs, files in os.walk(RUTA_CARPETA_DATA):
        for nombre_archivo in files:
            # Filtro de extensiones
            if nombre_archivo.lower().endswith(('.png', '.jpg', '.jpeg')):
                
                ruta_completa = os.path.join(root, nombre_archivo)
                
                # Extraemos el nombre de la especie basándonos en la carpeta que contiene la imagen
                nombre_especie = os.path.basename(root)

                datos_imagenes.append({
                    'nombre_archivo': nombre_archivo,
                    'especie': nombre_especie,
                    'ruta_completa': ruta_completa
                })

    total_imgs = len(datos_imagenes)
    print(f"Total de imágenes encontradas: {total_imgs}")

    if total_imgs == 0:
        print("No se encontraron imágenes para procesar.")
        return

    # Crear el DataFrame inicial
    df_metadatos = pd.DataFrame(datos_imagenes)

    # --- 2. PROCESAMIENTO Y LIMPIEZA ---
    
    # Eliminar la extensión del archivo para facilitar el parsing
    df_metadatos['nombre_base'] = df_metadatos['nombre_archivo'].str.rsplit('.', n=1).str[0]

    # Dividir la cadena por el guion '-'
    partes = df_metadatos['nombre_base'].str.split('-', expand=True)

    # --- 3. EXTRACCIÓN: EXCAVACIÓN Y PROFUNDIDAD ---
    
    # Obtenemos la primera parte de la división (ej. 'q52', 'qm52', 'qx')
    primera_parte = partes[0].copy()

    # Regex para separar letras iniciales (excavación) de números/corchetes (profundidad)
    regex_pattern = r'^([a-zA-Z\[\]]+)(.*)$'
    extraccion = primera_parte.str.extract(regex_pattern, expand=True)

    df_metadatos['excavacion'] = extraccion[0]
    df_metadatos['profundidad'] = extraccion[1].fillna('') 

    # Si la profundidad es un valor vacío,toda la primera parte es la excavación (ej. 'qx')
    mask_vacia = df_metadatos['profundidad'] == ''
    df_metadatos.loc[mask_vacia, 'profundidad'] = primera_parte[mask_vacia].str.replace(regex_pattern, '', regex=True)

    # --- 4. EXTRACCIÓN: TRILOBITE Y NÚMERO DE FOTO ---
    
    # El segundo elemento de la división por '-' es siempre el 'num_trilobite'
    df_metadatos['num_trilobite'] = partes[1].copy()

    # El tercer elemento de la división por '-' es el 'num_foto' (si aparece)
    df_metadatos['num_foto'] = partes[2].fillna(np.nan).copy()

    # --- 5. GUARDADO ---
    
    # Reordenamos las columnas y ordenamos por especie y nombre de archivo
    cols_ordenadas = ['nombre_archivo', 'especie', 'excavacion', 'profundidad', 'num_trilobite', 'num_foto', 'ruta_completa']
    df_final = df_metadatos[cols_ordenadas]
    df_final = df_final.sort_values(by=['especie', 'nombre_archivo'])

    try:
        df_final.to_csv(RUTA_CSV_SALIDA, index=False)
        print(f"\nCSV exportado exitosamente a: {RUTA_CSV_SALIDA}")
    except Exception as e:
        print(f"\nError al guardar el CSV: {e}")

if __name__ == "__main__":
    main()