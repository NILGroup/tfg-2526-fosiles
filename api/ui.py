import streamlit as st
import requests
import base64
from io import BytesIO
from PIL import Image

st.title("TFG Fósiles")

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
                
                # Decodificar y mostrar la imagen con la máscara
                img_data = base64.b64decode(data["imagen_procesada"])
                img_procesada = Image.open(BytesIO(img_data))
                st.image(img_procesada, caption="Máscara de la Regla Detectada")
                
                # Guardar el ratio en la sesión para medir a mano después
                st.session_state["ratio"] = data['ratio_px_mm']
            else:
                st.error(f"Error: {data['error']}")