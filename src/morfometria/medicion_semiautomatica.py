"""
MÓDULO: Medidor Interactivo de Escala y Geometría (OpenCV)
---------------------------------------------------------
PROPÓSITO:
Permitir la medición manual de especímenes (fósiles) mediante una interfaz 
gráfica. El script calcula una relación de escala basada en una referencia 
conocida (regla) y la aplica a una distancia arbitraria marcada por el usuario.

FUNCIONAMIENTO:
Utiliza el sistema de eventos de ratón de OpenCV (`setMouseCallback`) para 
capturar coordenadas espaciales. Implementa la fórmula de la distancia 
euclidiana para convertir desplazamientos de píxeles en unidades físicas (mm).

FLUJO DE TRABAJO (SISTEMA DE 4 CLICS):
1. Calibración (Puntos 1 y 2): El usuario marca una distancia conocida en la 
   regla (por defecto 1 mm). El script calcula el factor: 
   $Escala = \frac{\text{Distancia en Píxeles}}{\text{Distancia Real (mm)}}$.
2. Medición (Puntos 3 y 4): El usuario marca el inicio y fin del espécimen. 
   El script calcula la distancia en píxeles del fósil.
3. Conversión: Se aplica el factor de escala para obtener la medida real:
   $\text{Medida} = \frac{\text{Px Fósil}}{Escala}$.
4. Feedback Visual: Dibuja líneas de referencia y etiquetas de texto con el 
   resultado directamente sobre la imagen en tiempo real.
5. Control de Usuario: Permite el reinicio rápido ('r') para corregir errores 
   de clic sin cerrar la aplicación.
"""
import cv2
import math
from pathlib import Path

# --- VARIABLES GLOBALES ---
# Usamos variables globales para que la función de callback pueda acceder a ellas
puntos = []          # Lista para almacenar los 4 clics (r1, r2, f1, f2)
img_copia = None     # Copia de la imagen para dibujar sobre ella

# 1. Ruta de la imagen
script_path = Path(__file__).resolve().parents[2]
IMAGE_PATH = script_path / 'data/redlichia/qm806[32].jpg' # Imagen de ejemplo

# 2. Distancia real en mm entre los dos primeros clics (por defecto 1 mm)
DISTANCIA_CALIBRACION_MM = 1.0
# -----------------------------------------------------------------


# --- Función de Cálculo ---
def calcular_distancia_pixeles(p1, p2):
    """Calcula la distancia euclidiana entre dos puntos (x,y)"""
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

# --- Función de Callback del Ratón ---
def clic_evento(event, x, y, flags, param):
    """
    Esta función se ejecuta CADA VEZ que se mueve o hace clic con el ratón.
    Nos interesa solo el evento de 'clic izquierdo hacia abajo'.
    """
    global puntos, img_copia

    # Registrar solo el clic izquierdo
    if event == cv2.EVENT_LBUTTONDOWN:
        
        # Solo actuar si aún no se han recogido los 4 puntos
        if len(puntos) < 4:
            # Almacenar el punto
            puntos.append((x, y))
            
            # Dibujar feedback visual (un círculo verde)
            cv2.circle(img_copia, (x, y), 5, (0, 255, 0), -1)
            
            # Dar siguiente instrucción en la consola
            if len(puntos) == 1:
                print(f"Punto 1 (Regla inicio) guardado en ({x},{y}).")
                print(f"--> Haz clic en el SEGUNDO punto de la regla (a {DISTANCIA_CALIBRACION_MM} mm).")
            elif len(puntos) == 2:
                print(f"Punto 2 (Regla fin) guardado en ({x},{y}).")
                print("--> Ahora, haz clic en el PRIMER punto del fósil.")
            elif len(puntos) == 3:
                print(f"Punto 1 (Fósil inicio) guardado en ({x},{y}).")
                print("--> Finalmente, haz clic en el SEGUNDO punto del fósil.")
            
        # Si ya se han recogido los 4 puntos, calcular y mostrar
        if len(puntos) == 4:
            print(f"Punto 2 (Fósil fin) guardado en ({x},{y}).")
            print("\n¡Calculando...!")
            
            # 1. Asignar puntos para más claridad
            p_regla1 = puntos[0]
            p_regla2 = puntos[1]
            p_fosil1 = puntos[2]
            p_fosil2 = puntos[3]
            
            # 2. Calcular escala
            dist_pix_regla = calcular_distancia_pixeles(p_regla1, p_regla2)
            
            if dist_pix_regla == 0:
                print("Error: Los puntos de la regla están en el mismo sitio.")
                puntos = [] # Reiniciar
                return

            escala_px_por_mm = dist_pix_regla / DISTANCIA_CALIBRACION_MM
            
            # 3. Calcular medida fósil
            dist_pix_fosil = calcular_distancia_pixeles(p_fosil1, p_fosil2)
            medida_real_fosil = dist_pix_fosil / escala_px_por_mm
            
            # 4. Mostrar resultados en consola
            print(f"\n--- RESULTADOS ---")
            print(f"Distancia píxeles (Regla): {dist_pix_regla:.2f} px")
            print(f"Distancia real (Regla):    {DISTANCIA_CALIBRACION_MM} mm")
            print(f"==> Escala:                {escala_px_por_mm:.2f} px/mm")
            print(f"--------------------")
            print(f"Distancia píxeles (Fósil): {dist_pix_fosil:.2f} px")
            print(f"==> MEDIDA FÓSIL:          {medida_real_fosil:.2f} mm")

            # 5. Dibujar líneas y texto en la imagen
            # Línea de regla (verde)
            cv2.line(img_copia, p_regla1, p_regla2, (0, 255, 0), 2)
            # Línea de fósil (verde)
            cv2.line(img_copia, p_fosil1, p_fosil2, (0, 255, 0), 2)
            
            # Texto de la medida
            texto_medida = f"{medida_real_fosil:.2f} mm"
            # Colocar el texto cerca del primer punto del fósil
            cv2.putText(img_copia, texto_medida, (p_fosil1[0], p_fosil1[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            print("\nMedida completada. Pulsa 'r' para reiniciar o 'q' para salir.")

# --- Función Principal (Main) ---
def main():
    global img_copia, puntos, img
    
    # Cargar la imagen
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print(f"Error: No se pudo cargar la imagen en '{IMAGE_PATH}'")
        print("Asegúrate de que el nombre del archivo y la ruta son correctos.")
        return
        
    # Crear una copia para dibujar
    img_copia = img.copy() 
    
    # Crear la ventana y vincular la función de callback
    ventana_nombre = "Medidor de Fosiles - Haz 4 clics"
    cv2.namedWindow(ventana_nombre, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(ventana_nombre, clic_evento)
    
    print("--- INSTRUCCIONES ---")
    print(f"Distancia de calibración definida: {DISTANCIA_CALIBRACION_MM} mm")
    print("1. Haz clic en el PRIMER punto de la regla.")
    print("\nPulsa 'r' para REINICIAR los puntos.")
    print("Pulsa 'q' o 'ESC' para SALIR.")
    
    # Bucle principal para mostrar la imagen
    while True:
        # Mostrar la imagen (que se va actualizando en el callback)
        cv2.imshow(ventana_nombre, img_copia)
        
        # Esperar por una tecla
        key = cv2.waitKey(1) & 0xFF
        
        # Salir si se pulsa 'q' o 'ESC'
        if key == ord('q') or key == 27:
            break
        
        # Reiniciar si se pulsa 'r'
        if key == ord('r'):
            print("\n--- REINICIANDO ---")
            puntos = []
            img_copia = img.copy() # Restaurar la imagen limpia
            print(f"1. Haz clic en el PRIMER punto de la regla.")

    # Cerrar todas las ventanas al salir
    cv2.destroyAllWindows()

# --- Ejecutar el script ---
if __name__ == "__main__":
    main()