import streamlit as st
import requests
import base64
import math
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(layout="wide")
st.title("TFG Fósiles")

# --- Inicializar variables de estado ---
if "step" not in st.session_state:
    st.session_state["step"] = 0  # 0: Inicio, 1: Regla, 2: Finalizado
if "ratio" not in st.session_state:
    st.session_state["ratio"] = None
if "img_final" not in st.session_state:
    st.session_state["img_final"] = None
if "mediciones" not in st.session_state:
    st.session_state["mediciones"] = [] # Lista de diccionarios {p1, p2, label, dist}
if "clicks_temp" not in st.session_state:
    st.session_state["clicks_temp"] = [] # Puntos temporales del clic actual
# Variable para reiniciar el widget de coordenadas
if "widget_key" not in st.session_state:
    st.session_state["widget_key"] = 0

# --- Layout Principal ---
col_izq, col_der = st.columns([1, 1])

# --- Columna izquierda ---
with col_izq:
    # Contenedor para mostrar la imagen
    contenedor_imagen = st.empty()

# --- Columna derecha: panel lateral ---
with col_der:
    # Título del panel lateral
    st.subheader("Controles")

    # Sección para subir la imagen
    image_file = st.file_uploader("Sube una foto", type=["jpg", "png"])

    # Lógica para resetear la aplicación si el usuario borra la imagen
    if image_file is None and st.session_state["step"] > 0:
        st.session_state["step"] = 0
        st.session_state["ratio"] = None
        st.session_state["img_final"] = None
        st.session_state["mediciones"] = []
        st.session_state["clicks_temp"] = []
        st.session_state["widget_key"] = 0
        if "bbox" in st.session_state:
            del st.session_state["bbox"]
        st.rerun()
    
    # Botón para iniciar el análisis
    boton_analizar = False
    if image_file and st.session_state["step"] == 0:
        boton_analizar = st.button("Analizar imagen", disabled=image_file is None)
    
    # Contenedor para mostrar información y mensajes de estado
    contenedor_info = st.empty()

    # Marcador de posición para la lista de mediciones
    contenedor_lista_medidas = st.container()

# --- Lógica de la Aplicación ---
if image_file:

    # Mostrar imagen original si no se ha empezado el análisis
    if st.session_state["step"] == 0:
        image = Image.open(image_file).convert("RGB")
        contenedor_imagen.image(image, caption="Imagen Original", width="stretch")

    # Si se ha hecho clic en "Analizar imagen", procesar la imagen
    if boton_analizar:

        # Resetear variables
        st.session_state["clicks_temp"] = []
        st.session_state["mediciones"] = []

        # --- PASO 1: REGLA ---
        with contenedor_info.spinner("Detectando regla y calibrando..."):
            try:
                files = {"file": (image_file.name, image_file.getvalue(), image_file.type)}
                response_regla = requests.post("http://localhost:8000/procesar-regla/", files=files)

                if response_regla.status_code == 200:
                    data = response_regla.json()
                    img_bytes_r = base64.b64decode(data["imagen_procesada"])
                    img_r = Image.open(BytesIO(img_bytes_r))

                    st.session_state["ratio"] = data["ratio_px_mm"]
                    st.session_state["step"] = 1

                    contenedor_info.success(f"Regla detectada. Ratio: {data['ratio_px_mm']:.2f} px/mm")
                    contenedor_imagen.image(img_r, caption="Paso 1: Regla Detectada", width="stretch")

                else:
                    st.error("Error al detectar la regla.")
            except Exception as e:
                st.error(f"Error de conexión: {e}")

# Si ya se ha segmentado la regla (PASO 1 completado)
if st.session_state["step"] >= 1:

    if st.session_state["step"] == 1:

        # --- PASO 2: TRILOBITE ---
        with contenedor_info.spinner("Segmentando trilobite..."):

            files_t = {"file": (image_file.name, img_bytes_r, image_file.type)}
            res_trilo = requests.post("http://localhost:8000/segmentar-trilobite/", files=files_t)

            if res_trilo.status_code == 200:
                data_t = res_trilo.json()
                img_bytes_final = base64.b64decode(data_t["imagen_procesada"])

                st.session_state["bbox"] = data_t["bbox"]
                st.session_state["img_final"] = Image.open(BytesIO(img_bytes_final)).convert("RGB")
                st.session_state["step"] = 2

                contenedor_info.success("Trilobite segmentado con éxito.")
                contenedor_imagen.image(st.session_state["img_final"], caption="Paso 2: Trilobite Segmentado", width="stretch")

            else:
                st.error("Error en la segmentación del trilobite")

# --- Modo Interactivo (Medición) ---
if st.session_state["step"] == 2 and st.session_state["img_final"]:
    
    # Copia de la imagen para mostrar en el visor (no se modifica la original)
    original = st.session_state["img_final"]
    w_original, h_original = original.size

    # Definimos un ancho fijo para el visor interactivo (ej. 800px)
    # Esto asegura que las coordenadas del clic coincidan con el dibujo
    ANCHO_VISOR = 800
    ratio_escala = ANCHO_VISOR / w_original
    alto_visor = int(h_original * ratio_escala)
    
    # Redimensionamos la imagen que se muestra
    img_visor = original.resize((ANCHO_VISOR, alto_visor))
    # Convertir a RGBA para poder usar transparencias
    img_visor = img_visor.convert("RGBA")

    # Capa separada para dibujar las cajas semitransparentes
    overlay = Image.new("RGBA", img_visor.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay) 

    # Fuente
    font = ImageFont.load_default(size=20)

    # Dibujar mediciones guardadas
    for m in st.session_state["mediciones"]:
        # Convertir Real -> Visor
        p1 = (m["p1"][0] * ratio_escala, m["p1"][1] * ratio_escala)
        p2 = (m["p2"][0] * ratio_escala, m["p2"][1] * ratio_escala)
        # Dibujar línea
        draw.line([p1, p2], fill="#00FFFF", width=3)
        # Dibujar puntos
        r = 4
        draw.ellipse([p1[0]-r, p1[1]-r, p1[0]+r, p1[1]+r], fill="#00FFFF")
        draw.ellipse([p2[0]-r, p2[1]-r, p2[0]+r, p2[1]+r], fill="#00FFFF")
        # Dibujar etiqueta
        #draw.text((p1[0], p1[1]-30), f"{m['label']}", fill="white", stroke_width=1, stroke_fill="black", font=font)
        
        # Obtener bounding box del texto (left, top, right, bottom)
        bbox = draw.textbbox((p1[0], p1[1]-20), f"{m['label']}", font=font, anchor="ms", align="center")
        
        # Expandir un poco la caja (padding)
        padding = 4
        rect_bbox = (bbox[0]-padding, bbox[1]-padding, bbox[2]+padding, bbox[3]+padding)

        # 3. Dibujar rectángulo de fondo negro semitransparente
        draw.rectangle(rect_bbox, fill=(0, 0, 0, 180)) # El 180 es la opacidad (0-255)
        
        # 4. Dibujar texto encima en blanco
        draw.text(
            (p1[0], p1[1]-20), 
            f"{m['label']}", 
            fill="white", 
            font=font, 
            anchor="ms", 
            align="center"
        )

    # Combinar la imagen original con el overlay de dibujos
    img_visor = Image.alpha_composite(img_visor, overlay)

    img_final_visor = img_visor.convert("RGB")
    draw_temp = ImageDraw.Draw(img_final_visor)

    # Dibujar clics temporales
    for pt in st.session_state["clicks_temp"]:
        r = 5
        draw_temp.ellipse([pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r], fill="red", outline="white")

    # Si hay dos clics temporales, dibujar la línea entre ellos
    if len(st.session_state["clicks_temp"]) == 2:
        p1_t = st.session_state["clicks_temp"][0]
        p2_t = st.session_state["clicks_temp"][1]
        draw_temp.line([p1_t, p2_t], fill="red", width=2)

    # Renderizar componente interactivo
    contenedor_info.info(
        """
        **Modo Medición:**
        1. Haz clic en **dos puntos** de la imagen para medir la distancia entre ellos.
        2. En la tabla, haz **doble clic** en la etiqueta para editarla.
        3. Para **borrar** una medida, selecciona la fila con el botón situado a su izquierda y haz clic en la papelera.
        """
    )
    with contenedor_imagen:
        value = streamlit_image_coordinates(
            img_final_visor, 
            key=f"canvas_{st.session_state['widget_key']}", 
            width=ANCHO_VISOR
        )

    # Capturar lógica de clic
    if value:
        point = (value["x"], value["y"])
        # Evitar duplicados por refresco
        if not st.session_state["clicks_temp"] or st.session_state["clicks_temp"][-1] != point:
            st.session_state["clicks_temp"].append(point)

            # Si ya hay dos puntos, calcular la distancia y guardar la medida
            if len(st.session_state["clicks_temp"]) == 2:
                p1_visor = st.session_state["clicks_temp"][0]
                p2_visor = st.session_state["clicks_temp"][1]
                
                # Calcular distancia en PIXELES DEL VISOR
                dist_px_visor = math.dist(p1_visor, p2_visor)
                
                # Convertir a PIXELES REALES y luego a MM
                dist_px_real = dist_px_visor / ratio_escala
                dist_mm = dist_px_real / st.session_state["ratio"]
                
                # Generar etiqueta automática
                num_medida = len(st.session_state["mediciones"]) + 1
                etiqueta = f"Medida {num_medida}"
                
                # Guardar en coordenadas REALES
                p1_real = (p1_visor[0] / ratio_escala, p1_visor[1] / ratio_escala)
                p2_real = (p2_visor[0] / ratio_escala, p2_visor[1] / ratio_escala)

                st.session_state["mediciones"].append({
                    "p1": p1_real,
                    "p2": p2_real,
                    "label": etiqueta,
                    "dist_mm": dist_mm
                })
                
                # Limpiar temporales y reiniciar key para el siguiente par
                st.session_state["clicks_temp"] = [] 
                st.session_state["widget_key"] += 1 

            st.rerun()

    # Interfaz lateral para gestionar las medidas (panel lateral derecho)
    with contenedor_lista_medidas:
        
        # Lista de mediciones guardadas
        if st.session_state["mediciones"]:
            #st.markdown("##### 📋 Mediciones")

            # Lista de diccionarios
            data_for_table = []
            for i, m in enumerate(st.session_state["mediciones"]):
                data_for_table.append({
                    "Etiqueta": m["label"],
                    "Valor (mm)": round(m["dist_mm"], 2),
                    "ID": i # Guardar índice para saber cuál borrar/editar
                })

            # Editor de datos
            edited_df = st.data_editor(
                data_for_table,
                column_config={
                    "ID": None, # Ocultar la columna ID
                    "Etiqueta": st.column_config.TextColumn(
                        "Etiqueta",
                        help="Haz doble clic para editar el nombre",
                        required=True
                    ),
                    "Valor (mm)": st.column_config.NumberColumn(
                        "Valor (mm)",
                        format="%.2f",
                        disabled=True # No permitir editar el valor numérico
                    )
                },
                disabled=["Valor (mm)"], # Asegurar que solo la etiqueta es editable
                hide_index=True,
                num_rows="dynamic", # Permite borrar filas seleccionándolas y pulsando Supr
                key="editor_medidas"
            )

            # SINCRONIZAR CAMBIOS (Detectar ediciones o borrados en la tabla)
            
            # Detectar filas borradas
            if len(edited_df) < len(st.session_state["mediciones"]):
                # Reconstruimos la lista de mediciones basándonos en los IDs que quedan en la tabla
                ids_restantes = [row["ID"] for row in edited_df]
                nuevas_mediciones = [st.session_state["mediciones"][i] for i in ids_restantes]
                st.session_state["mediciones"] = nuevas_mediciones
                st.rerun()

            # Detectar cambios de nombre (Etiqueta)
            elif len(edited_df) == len(st.session_state["mediciones"]):
                cambios = False
                for index, row in enumerate(edited_df):
                    original_idx = row["ID"]
                    # Si el orden ha cambiado o el texto ha cambiado
                    if st.session_state["mediciones"][original_idx]["label"] != row["Etiqueta"]:
                        st.session_state["mediciones"][original_idx]["label"] = row["Etiqueta"]
                        cambios = True
                
                if cambios:
                    st.rerun()

            # Botón para borrar todo
            if st.button("Borrar todas", type="primary"):
                 st.session_state["mediciones"] = []
                 st.rerun()
