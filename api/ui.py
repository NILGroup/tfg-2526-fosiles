import streamlit as st
import requests
import base64
import math
from io import BytesIO
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

st.title("TFG Fósiles")

# --- 1. Inicializar variables de estado ---
if "ratio" not in st.session_state:
    st.session_state["ratio"] = None
if "img_procesada" not in st.session_state:
    st.session_state["img_procesada"] = None
# Variable para guardar los clics del usuario
if "puntos_medicion" not in st.session_state:
    st.session_state["puntos_medicion"] = []

subida = st.file_uploader("Sube una foto de un fósil", type=["jpg", "png"])

if subida:
    if st.button("Analizar imagen"):
        files = {"file": (subida.name, subida.getvalue(), subida.type)}
        with st.spinner("Procesando en FastAPI..."):
            try:
                response = requests.post("http://localhost:8000/procesar-regla/", files=files)
                if response.status_code == 200:
                    data = response.json()
                    if data.get("success"):
                        st.success(f"Ratio detectado: {data['ratio_px_mm']:.4f} px/mm")
                        img_data = base64.b64decode(data["imagen_procesada"])
                        st.session_state["img_procesada"] = Image.open(BytesIO(img_data))
                        st.session_state["ratio"] = data['ratio_px_mm']
                        # Resetear los puntos al subir nueva foto
                        st.session_state["puntos_medicion"] = []
                    else:
                        st.error(f"Error: {data.get('error', 'Desconocido')}")
                else:
                    st.error("Error al conectar con el servidor.")
            except Exception as e:
                st.error(f"Error de conexión: {e}")

    # --- 2. Mostrar la regla detectada ---
    if st.session_state["img_procesada"]:
        st.image(st.session_state["img_procesada"], caption="Máscara de la Regla Detectada")

    # --- 3. Herramienta de Medición por Clics ---
    if st.session_state["ratio"]:
        st.divider()
        st.subheader("📐 Medición Interactiva")
        st.write("Haz **un clic** para marcar el inicio y **otro clic** para marcar el final de la medida.")

        img_medir = Image.open(subida).convert("RGB")
        
        # Redimensionar la imagen para la pantalla
        MAX_WIDTH = 800
        factor_escala = 1
        if img_medir.width > MAX_WIDTH:
            factor_escala = img_medir.width / MAX_WIDTH
            nueva_altura = int(img_medir.height / factor_escala)
            img_mostrar = img_medir.resize((MAX_WIDTH, nueva_altura))
        else:
            img_mostrar = img_medir.copy()

        # Dibujar los puntos o la línea sobre la imagen *antes* de mostrarla
        img_dibujada = img_mostrar.copy()
        draw = ImageDraw.Draw(img_dibujada)
        r = 5 
        
        if len(st.session_state["puntos_medicion"]) == 1:
            # Dibujar solo el primer punto
            p1 = st.session_state["puntos_medicion"][0]
            draw.ellipse([p1[0]-r, p1[1]-r, p1[0]+r, p1[1]+r], fill="red")
            
        elif len(st.session_state["puntos_medicion"]) == 2:
            # Dibujar la línea entre los dos puntos
            p1 = st.session_state["puntos_medicion"][0]
            p2 = st.session_state["puntos_medicion"][1]
            draw.line([p1, p2], fill="red", width=3)
            draw.ellipse([p1[0]-r, p1[1]-r, p1[0]+r, p1[1]+r], fill="blue")
            draw.ellipse([p2[0]-r, p2[1]-r, p2[0]+r, p2[1]+r], fill="blue")

        # Mostrar la imagen que captura los clics
        value = streamlit_image_coordinates(img_dibujada, key="medidor")

        # Procesar el clic del usuario
        if value is not None:
            punto_actual = (value["x"], value["y"])
            
            # Solo guardamos el punto si es distinto al último que guardamos
            if not st.session_state["puntos_medicion"] or st.session_state["puntos_medicion"][-1] != punto_actual:
                
                # Si ya había 2 puntos de antes, borramos y empezamos una medida nueva
                if len(st.session_state["puntos_medicion"]) >= 2:
                    st.session_state["puntos_medicion"] = [punto_actual]
                else:
                    st.session_state["puntos_medicion"].append(punto_actual)
                
                st.rerun()

        if len(st.session_state["puntos_medicion"]) == 2:
            p1 = st.session_state["puntos_medicion"][0]
            p2 = st.session_state["puntos_medicion"][1]
            
            w = abs(p2[0] - p1[0])
            h = abs(p2[1] - p1[1])
            dist_canvas = math.sqrt(w**2 + h**2)
            
            dist_px_real = dist_canvas * factor_escala
            dist_mm = dist_px_real / st.session_state["ratio"]
            
            st.success(f"### 📏 Distancia medida: {dist_mm:.2f} mm")
            
            if st.button("Borrar línea"):
                st.session_state["puntos_medicion"] = []
                st.rerun()