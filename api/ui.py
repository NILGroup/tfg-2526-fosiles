import streamlit as st
import requests
import base64
import math
from io import BytesIO
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.title("TFG Fósiles")

# --- 1. Inicializar variables de estado ---
if "ratio" not in st.session_state:
    st.session_state["ratio"] = None
if "img_procesada" not in st.session_state:
    st.session_state["img_procesada"] = None

subida = st.file_uploader("Sube una foto de un fósil", type=["jpg", "png"])

if subida:
    # Botón para disparar el proceso en FastAPI
    if st.button("Analizar imagen"):
        files = {"file": (subida.name, subida.getvalue(), subida.type)}
        
        with st.spinner("El servidor FastAPI está procesando..."):
            response = requests.post("http://localhost:8000/procesar-regla/", files=files)
        
        if response.status_code == 200:
            data = response.json()
            if data["success"]:
                st.success(f"Ratio detectado: {data['ratio_px_mm']:.4f} px/mm")
                
                # Decodificar y guardar la imagen en la memoria (session_state)
                img_data = base64.b64decode(data["imagen_procesada"])
                st.session_state["img_procesada"] = Image.open(BytesIO(img_data))
                
                # Guardar el ratio en la sesión
                st.session_state["ratio"] = data['ratio_px_mm']
            else:
                st.error(f"Error: {data['error']}")

    # --- 2. Mostrar la regla detectada ---
    # Al ponerlo fuera del botón, se mostrará siempre que exista en la memoria
    if st.session_state["img_procesada"]:
        st.image(st.session_state["img_procesada"], caption="Máscara de la Regla Detectada")

    # --- 3. Herramienta de Medición Interactiva ---
    if st.session_state["ratio"]:
        st.divider()
        st.subheader("📐 Medición Interactiva")
        st.write("Haz clic, **arrastra el ratón** para dibujar la línea sobre el fósil y suelta.")

        # Cargar la imagen original
        img_medir = Image.open(subida).convert("RGB")
        
        # Redimensionar visualmente para que quepa en la pantalla
        MAX_WIDTH = 800
        if img_medir.width > MAX_WIDTH:
            factor_escala = img_medir.width / MAX_WIDTH
            nueva_altura = int(img_medir.height / factor_escala)
            img_mostrar = img_medir.resize((MAX_WIDTH, nueva_altura))
        else:
            factor_escala = 1
            img_mostrar = img_medir

        # Crear el lienzo interactivo 
        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)", 
            stroke_width=3,
            stroke_color="blue",        
            background_image=img_mostrar,
            update_streamlit=True,
            height=img_mostrar.height,
            width=img_mostrar.width,
            drawing_mode="line",          
            key="canvas",
        )

        # --- 4. Procesar las líneas dibujadas ---
        if canvas_result.json_data is not None:
            objetos = canvas_result.json_data["objects"]
            # Filtramos solo las líneas que el usuario ha dibujado
            lineas = [obj for obj in objetos if obj["type"] == "line"]
            
            if lineas:
                st.write("### 📝 Registro de Mediciones")
                
                for i, linea in enumerate(lineas):
                    # 1. Calcular tamaño en el canvas (Teorema de Pitágoras)
                    w = linea["width"] * linea["scaleX"]
                    h = linea["height"] * linea["scaleY"]
                    dist_canvas = math.sqrt(w**2 + h**2)
                    
                    # 2. Devolver la medida a los píxeles reales de la foto original
                    dist_px_real = dist_canvas * factor_escala
                    
                    # 3. Convertir a milímetros con el ratio de tu FastAPI
                    dist_mm = dist_px_real / st.session_state["ratio"]
                    
                    st.info(f"**Medida {i+1}:** {dist_mm:.2f} mm")
                
                # Explicación para el usuario
                st.caption("💡 Puedes usar el icono de la papelera en el lienzo para borrar líneas, o seleccionarlas y moverlas.")