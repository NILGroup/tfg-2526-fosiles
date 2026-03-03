import os
import urllib.request
import sys

# URL de descarga de los pesos del modelo SAM (ViT-H)
URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
# Ruta relativa desde la raíz del proyecto
DEST_DIR = "models"
FILENAME = "sam_vit_h_4b8939.pth"
FILE_PATH = os.path.join(DEST_DIR, FILENAME)

def descargar_pesos():
    # Asegurar que el directorio destino existe
    if not os.path.exists(DEST_DIR):
        print(f"Creando directorio {DEST_DIR}...")
        os.makedirs(DEST_DIR, exist_ok=True)

    # Comprobar si el archivo ya existe
    if os.path.exists(FILE_PATH):
        print(f"El archivo de pesos ya existe en: {FILE_PATH}")
        print("No es necesario descargar nada.")
        return

    print(f"Descargando pesos del modelo SAM desde {URL}...")
    print(f"Destino: {FILE_PATH}")
    
    try:
        # Descarga con reporte de progreso simple
        def reporthook(block_num, block_size, total_size):
            read_so_far = block_num * block_size
            if total_size > 0:
                percent = read_so_far * 1e2 / total_size
                s = f"\rDescargado: {read_so_far / (1024*1024):.2f} MB / {total_size / (1024*1024):.2f} MB ({percent:.2f}%)"
                sys.stdout.write(s)
                if read_so_far >= total_size: # near the end
                    sys.stdout.write("\n")

        urllib.request.urlretrieve(URL, FILE_PATH, reporthook)
        print("\nDescarga completada exitosamente.")
        
    except Exception as e:
        print(f"\nError durante la descarga: {e}")
        # Si falla, borrar el archivo parcial si se creó
        if os.path.exists(FILE_PATH):
            os.remove(FILE_PATH)
        sys.exit(1)

if __name__ == "__main__":
    descargar_pesos()
