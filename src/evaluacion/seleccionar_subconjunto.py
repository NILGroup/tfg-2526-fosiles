import pandas as pd
import os
import shutil

def main():
    # --- CONFIGURACIÓN ---
    # Ruta al archivo CSV con los datos
    # Nota: Asegúrate de ejecutar este script desde la carpeta correcta para que encuentre '..'
    csv_path = '../metadatos/metadatos_imagenes.csv'
    
    # Nombre de la carpeta donde se guardarán las fotos procesadas
    output_dir = 'subconjunto_imagenes'

    # Función para filtrar num_foto (vacío o contiene un '1')
    def filtro_foto(val):
        # Si es nulo (NaN) o string vacío, es válido
        if pd.isna(val) or str(val).strip() == '':
            return True
        # Convertimos a string y buscamos si hay un '1'
        return '1' in str(val)

    # --- 1. CARGAR Y FILTRAR DATOS ---
    if not os.path.exists(csv_path):
        print(f"Error: No se encuentra el archivo CSV en: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    # Aplicamos el filtro
    df_filtrado = df[df['num_foto'].apply(filtro_foto)].copy()

    print(f"Total imágenes tras filtrar por num_foto: {len(df_filtrado)}")

    # --- 2. SELECCIONAR 10 POR ESPECIE ---
    # Agrupamos por especie y tomamos una muestra aleatoria
    # Si una especie tiene menos de 10 fotos, toma todas las que tenga
    if len(df_filtrado) > 0:
        df_seleccion = df_filtrado.groupby('especie', group_keys=False).apply(
            lambda x: x.sample(min(len(x), 10), random_state=33)
        )
        print(f"Total imágenes seleccionadas (10 por especie): {len(df_seleccion)}")
    else:
        print("No hay imágenes que cumplan el filtro.")
        return

    # --- 3. PREPARAR CARPETAS DE SALIDA ---
    # Nombres de las 3 subcarpetas
    subcarpetas = ['batch_1', 'batch_2', 'batch_3']

    # Crear estructura de carpetas (limpia si ya existe para evitar mezclas)
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    for sub in subcarpetas:
        os.makedirs(os.path.join(output_dir, sub))

    # --- 4. COPIAR, RENOMBRAR Y DISTRIBUIR ---
    # Iteramos sobre el dataframe seleccionado
    # Usamos enumerate para tener un índice (i) que nos ayude a repartir en 3
    for i, row in enumerate(df_seleccion.itertuples()):
        
        # Ruta original (usamos la columna ruta_completa del CSV)
        src_path = row.ruta_completa
        
        # Nuevo nombre: especie-nombre_original
        nuevo_nombre = f"{row.especie}-{row.nombre_archivo}"
        
        # Decidir en qué subcarpeta va (distribución equitativa usando el operador módulo %)
        carpeta_destino = subcarpetas[i % 3]
        
        # Ruta final completa
        dest_path = os.path.join(output_dir, carpeta_destino, nuevo_nombre)
        
        # Copiar el archivo (copy2 preserva metadatos)
        try:
            shutil.copy2(src_path, dest_path)
        except FileNotFoundError:
            print(f"Error: No se encontró el archivo original: {src_path}")
        except Exception as e:
            print(f"Error copiando {nuevo_nombre}: {e}")

    print("\n¡Proceso terminado!")
    print(f"Las imágenes se han guardado en la carpeta '{output_dir}'")

if __name__ == "__main__":
    main()