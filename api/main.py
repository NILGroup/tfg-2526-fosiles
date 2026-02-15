from fastapi import FastAPI, File, UploadFile, HTTPException
import cv2
import numpy as np

app = FastAPI()


@app.get("/")
def read_root():
    return {"message": "API de TFG Fósiles."}


@app.post("/upload-image/")
async def upload_image(file: UploadFile = File(...)):
    # Validación del tipo de archivo
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen JPG o PNG")

    try:
        # Leer los bytes del archivo subido
        contents = await file.read()
        
        # Convertir bytes a un array de numpy (formato OpenCV)
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")

        # Obtener dimensiones básicas (para probar)
        alto, ancho, _ = img.shape

        # --- AQUÍ ES DONDE LLAMARÁS A TUS MÓDULOS DE SRC LUEGO ---
        # ejemplo: resultado = detectar(img)
        # -------------------------------------------------------

        return {
            "archivo_recibido": file.filename,
            "dimensiones": f"{ancho}x{alto} px",
            "mensaje": "Imagen leída correctamente por OpenCV"
        }

    except Exception as e:
        return {"error": f"Hubo un problema al procesar la imagen: {str(e)}"}