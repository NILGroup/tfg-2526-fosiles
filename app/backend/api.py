"""API FastAPI del proyecto: define endpoints para detectar regla y segmentar trilobites,
delegando el procesamiento en los servicios de backend y devolviendo respuestas tipadas."""

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Union, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image as _PIL

# Importar funciones para procesar imágenes y máscaras
from .utils import (
    decode_image,
    encode_jpg_base64,
    encode_png_base64,
    parse_points,
    decode_png_base64_mask,
)

# Esquemas de respuesta de la API
from .schemas import (
    RespuestaError,
    RespuestaRegla,
    RespuestaTrilobite,
    RespuestaPunto,
    RespuestaContorno
)

# --- Configuración del proyecto y carga del modelo -------------

# Añadir directorio raíz a sys.path para importar módulos
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

MODEL_PATH = str(project_root / "models" / "sam_vit_h_4b8939.pth")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")
# ----------------------------------------------------------------

# Importar servicios de backend
from .service import BackendServices
services = BackendServices(MODEL_PATH)

# Inicialización de la app
def create_app() -> FastAPI:
    app = FastAPI(title="TFG Fósiles")

    # --- ENDPOINT RAÍZ --------------------------
    @app.get("/")
    def read_root():
        """Endpoint raíz para verificar que la API está funcionando."""
        return {"message": "API de TFG Fósiles."}

    # --- ENDPOINT REGLA --------------------------
    @app.post(
        "/procesar-regla/",
        response_model=Union[RespuestaRegla, RespuestaError],
        responses={
            400: {"model": RespuestaError, "description": "Error de validación de imagen"},
            500: {"model": RespuestaError, "description": "Error interno del servidor"},
        },
    )
    async def procesar_regla(file: UploadFile = File(...)):
        """Endpoint para procesar una imagen de regla y calcular el ratio px/mm."""

        # Validación del tipo de archivo
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="El archivo debe ser una imagen JPG o PNG")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            # Procesar la imagen usando los servicios de backend
            px_mm, res_img, escala_ref, error, detalles = services.procesar_regla(img)
            if error:
                return RespuestaError(error=error, detalles=detalles)

            return RespuestaRegla(
                ratio_px_mm=px_mm,
                imagen_procesada=encode_jpg_base64(res_img),
                escala_ref=escala_ref,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    # --- ENDPOINT SEGMENTAR TRILOBITE ------------------
    @app.post(
        "/segmentar-trilobite/",
        response_model=Union[RespuestaTrilobite, RespuestaError],
    )
    async def segmentar_trilobite(
        file: UploadFile = File(...),
        px_mm: float = Form(...)
    ):
        """Endpoint para segmentar un trilobite en una imagen dada."""

        # Validación del tipo de archivo
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            # Procesar la imagen usando los servicios de backend
            bbox, res_img, mask, error = services.segmentar_trilobite(img, px_mm)
            if error:
                return RespuestaError(error=error)

            return RespuestaTrilobite(
                imagen_procesada=encode_jpg_base64(res_img),
                mascara=encode_png_base64(mask),
                bbox=bbox,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))
        
    # --- ENDPOINT SEGMENTAR CON PUNTO ------------------
    @app.post(
        "/segmentar-punto/",
        response_model=Union[RespuestaPunto, RespuestaError],
    )
    async def segmentar_punto(
        file: UploadFile = File(...),
        x: Optional[float] = Form(None),
        y: Optional[float] = Form(None),
        point_label: int = Form(1),
        prompts_positivos: str = Form("[]"),
        prompts_negativos: str = Form("[]"),
        mascara_base: Optional[str] = Form(None),
        mascara_ref: Optional[str] = Form(None),
        caja: Optional[str] = Form(None),
        px_mm: Optional[float] = Form(None),
    ):
        """Endpoint para segmentar con uno o varios prompts y/o una caja."""

        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        if point_label not in (0, 1):
            raise HTTPException(status_code=400, detail="point_label debe ser 0 (negativo) o 1 (positivo)")

        try:
            contents = await file.read()
            img = decode_image(contents)

            positivos = parse_points(prompts_positivos)
            negativos = parse_points(prompts_negativos)
            mask_base_np = None
            if mascara_base:
                mask_base_np = decode_png_base64_mask(mascara_base)
            mask_ref_np = None
            if mascara_ref:
                mask_ref_np = decode_png_base64_mask(mascara_ref)

            # Parsear caja opcional [x_min, y_min, x_max, y_max]
            box = None
            if caja:
                box = json.loads(caja)

            if not positivos and not negativos and mask_base_np is None and box is None:
                if x is None or y is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Debes enviar x/y, prompts, o una caja",
                    )
                res_img, error = services.segmentar_con_punto(img, x, y, point_label)
                return (
                    RespuestaPunto(imagen_procesada=encode_jpg_base64(res_img))
                    if not error and res_img is not None
                    else RespuestaError(error=error or "Error desconocido")
                )

            res_img, mask_uint8, medidas, etiqueta_inferida, error = services.segmentar_con_prompts(
                img,
                positivos,
                negativos,
                mask_input=mask_ref_np,
                mask_base=mask_base_np,
                box=box,
                px_mm=px_mm,
            )

            if error or res_img is None:
                return RespuestaError(error=error or "Error desconocido")

            resp = RespuestaPunto(
                imagen_procesada=encode_jpg_base64(res_img),
            )
            if mask_uint8 is not None:
                resp.mascara = encode_png_base64(mask_uint8)
            if medidas is not None:
                resp.medidas = medidas
            if etiqueta_inferida is not None:
                resp.etiqueta_inferida = etiqueta_inferida
            return resp

        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))

    # --- ENDPOINT CONTORNO DE MÁSCARA ------------------
    @app.post(
        "/obtener-contorno/",
        response_model=Union[RespuestaContorno, RespuestaError],
    )
    async def obtener_contorno_mascara(
        mascara: str = Form(...),
    ):
        """Calcula el contorno suavizado de una máscara PNG codificada en base64."""
        try:
            mask_uint8 = decode_png_base64_mask(mascara)
            pts, error = services.obtener_contorno_mascara(mask_uint8)
            if error or not pts:
                return RespuestaError(error=error or "No se pudo calcular el contorno")

            return RespuestaContorno(contorno=[[int(x), int(y)] for x, y in pts])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))

    # --- ENDPOINT SEGMENTACIÓN AUTOMÁTICA DE PARTES ------------------
    @app.post("/segmentar-partes-automatico/")
    async def segmentar_partes_automatico(
        file: UploadFile = File(...),
        mascara_trilobite: str = Form(...),  # PNG en base64
        px_mm: Optional[float] = Form(None),
    ):
        """Segmenta cefalón/tórax/pigidio y lóbulo axial/pleurales mediante cajas automáticas."""
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")
        try:
            contents = await file.read()
            img = decode_image(contents)
            mask_bytes = base64.b64decode(mascara_trilobite)

            resultado = services.segmentar_partes_automatico(img, mask_bytes, px_mm=px_mm)

            def _serializar(resultados):
                out = []
                for r in resultados:
                    entry = {
                        "label":  r["label"],
                        "box":    r["box"],
                        "score":  float(r["score"]),
                        "medidas": r.get("medidas"),
                    }
                    # Imagen overlay → JPG base64
                    if r.get("img") is not None:
                        entry["img_b64"] = encode_jpg_base64(r["img"])
                    else:
                        entry["img_b64"] = None
                    # Máscara → PNG base64
                    if r.get("mask_uint8") is not None:
                        mask_pil = _PIL.fromarray(r["mask_uint8"])
                        buf = io.BytesIO()
                        mask_pil.save(buf, format="PNG")
                        entry["mask_b64"] = base64.b64encode(buf.getvalue()).decode()
                    else:
                        entry["mask_b64"] = None
                    out.append(entry)
                return out

            return JSONResponse({
                "success": True,
                "resultados_long":  _serializar(resultado["resultados_long"]),
                "resultados_trans": _serializar(resultado["resultados_trans"]),
            })
        except Exception as exc:
            return JSONResponse({"success": False, "error": str(exc)}, status_code=500)

    return app
