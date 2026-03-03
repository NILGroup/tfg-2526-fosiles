"""
MÓDULO: Configuración Automatizada de Dataset
--------------------------------------------
PROPÓSITO:
Este script automatiza la obtención y preparación de datos alojados en Google Drive.
Está diseñado para garantizar que el entorno de trabajo cuente con la estructura de carpetas necesaria antes de 
iniciar procesos de entrenamiento o análisis.

FUNCIONAMIENTO:
Utiliza la librería 'gdown' para la descarga desde Drive y 'zipfile' para la 
gestión de archivos comprimidos. El módulo es "idempotente": si la carpeta de 
destino ya existe, el script finaliza sin realizar acciones redundantes.

FLUJO DE TRABAJO:
1. Verificación: Comprueba si 'data/' ya existe para evitar descargas dobles.
2. Descarga: Obtiene el archivo ZIP mediante el FILE_ID de Google Drive.
3. Extracción: Descomprime el contenido en el directorio raíz.
4. Estandarización: Identifica la carpeta extraída y la renombra a 'data' 
   si el nombre original es distinto, manejando posibles conflictos previos.
5. Limpieza: Elimina el archivo .zip original para optimizar el espacio en disco.
"""
import os
import gdown
import zipfile
import shutil

# CONFIGURACIÓN
FILE_ID = '1_Bg5q72rqPn90o6hh1gNNRb_YcLtJzYv'
OUTPUT_ZIP = 'data.zip'
EXTRACT_FOLDER = 'data'

def setup_dataset():
    # 1. Comprobar si la carpeta ya existe
    if os.path.exists(EXTRACT_FOLDER):
        print(f"El dataset ya existe en '{EXTRACT_FOLDER}'.")
        return

    # 2. Descargar el ZIP si no existe
    if not os.path.exists(OUTPUT_ZIP):
        print("Descargando dataset desde Google Drive...")
        url = f'https://drive.google.com/uc?id={FILE_ID}'
        try:
            gdown.download(url, OUTPUT_ZIP, quiet=False)
        except Exception as e:
            print("Error en la descarga.")
            raise e

    # 3. Descomprimir
    print("Descomprimiendo archivos...")
    with zipfile.ZipFile(OUTPUT_ZIP, 'r') as zip_ref:
        nombre_carpeta_original = zip_ref.namelist()[0].split('/')[0]
        zip_ref.extractall(".") # Extrae en la raíz actual

    # 4. Renombrar la carpeta extraída a 'data' (si tiene otro nombre)
    if nombre_carpeta_original != EXTRACT_FOLDER:
        print(f"Renombrando carpeta '{nombre_carpeta_original}' a '{EXTRACT_FOLDER}'...")
        # Si por alguna razón hubo un error y quedó una carpeta 'data' a medias, esto previene fallos
        if os.path.exists(EXTRACT_FOLDER):
            shutil.rmtree(EXTRACT_FOLDER)
            
        os.rename(nombre_carpeta_original, EXTRACT_FOLDER)
    
    # 5. Limpieza (borrar el zip para ahorrar espacio)
    os.remove(OUTPUT_ZIP) 
    print("Dataset descargado correctamente.")

if __name__ == "__main__":
    setup_dataset()