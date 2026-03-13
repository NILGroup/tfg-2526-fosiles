import os
import sys
import json
from pathlib import Path
from threading import Lock, Thread
from typing import TYPE_CHECKING, Optional, Union, List, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .image_utils import decode_image, decode_mask_base64, encode_jpg_base64, encode_mask_base64
from .schemas import (
    MascaraCandidata,
    RespuestaError,
    RespuestaExito,
    RespuestaMascaras,
    RespuestaRefinarMascara,
    RespuestaTrilobite,
)


def _ensure_project_root_on_path() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    return project_root


PROJECT_ROOT = _ensure_project_root_on_path()
MODEL_PATH = str(PROJECT_ROOT / "models" / "sam_vit_h_4b8939.pth")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")

if TYPE_CHECKING:
    from .service import BackendServices

_services: Optional["BackendServices"] = None
_services_lock = Lock()
_services_loading = False
_services_error: Optional[str] = None


def _build_services_once() -> None:
    global _services, _services_loading, _services_error

    try:
        # Import perezoso para no penalizar el arranque de FastAPI
        # con cargas pesadas de torch/SAM hasta la primera petición.
        from .service import BackendServices

        _services = BackendServices(MODEL_PATH)
        _services_error = None
    except Exception as exc:
        _services_error = str(exc)
    finally:
        _services_loading = False


def _warm_services_async() -> None:
    global _services_loading
    if _services is not None or _services_loading:
        return
    _services_loading = True
    Thread(target=_build_services_once, daemon=True).start()


def get_services(block: bool = True) -> Optional["BackendServices"]:
    global _services, _services_loading, _services_error
    if _services is not None:
        return _services

    if not block:
        _warm_services_async()
        return None

    with _services_lock:
        if _services is not None:
            return _services
        _services_loading = True
        try:
            _build_services_once()
        except Exception:
            _services_loading = False
            raise
        if _services is None and _services_error:
            raise RuntimeError(_services_error)
        return _services


def _services_unavailable_error() -> str:
    if _services_error:
        return f"No se pudo inicializar SAM: {_services_error}"
    return "Modelo SAM inicializándose. Reintenta en unos segundos."


def _parse_points(raw: str) -> List[Tuple[float, float]]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Formato de prompts inválido: debe ser JSON") from exc

    if not isinstance(data, list):
        raise ValueError("Formato de prompts inválido: se esperaba una lista")

    points: List[Tuple[float, float]] = []
    for item in data:
        if isinstance(item, dict):
            if "x" not in item or "y" not in item:
                raise ValueError("Cada prompt debe contener x e y")
            x, y = float(item["x"]), float(item["y"])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            x, y = float(item[0]), float(item[1])
        else:
            raise ValueError("Cada prompt debe ser {'x':..., 'y':...} o [x, y]")
        points.append((x, y))
    return points


def create_app() -> FastAPI:
    app = FastAPI(title="TFG Fósiles")

    @app.on_event("startup")
    def _startup_warm_services():
        # Arranca la carga del modelo al iniciar el servidor para
        # evitar timeouts en la primera petición de usuario.
        _warm_services_async()

    @app.get("/")
    def read_root():
        """Endpoint raíz para verificar que la API está funcionando."""
        return {"message": "API de TFG Fósiles."}

    @app.get("/estado-modelo/")
    def estado_modelo():
        """Estado de inicialización del modelo SAM compartido."""
        return {
            "ready": _services is not None,
            "loading": bool(_services_loading),
            "error": _services_error,
        }

    @app.post(
        "/procesar-regla/",
        response_model=Union[RespuestaExito, RespuestaError],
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
            services = get_services(block=False)
            if services is None:
                return RespuestaError(error=_services_unavailable_error(), detalles="")
            px_mm, res_img, escala_ref, error, detalles = services.procesar_regla(img)
            if error:
                return RespuestaError(error=error, detalles=detalles)

            return RespuestaExito(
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

    @app.post(
        "/segmentar-trilobite/",
        response_model=Union[RespuestaTrilobite, RespuestaError],
    )
    async def segmentar_trilobite(file: UploadFile = File(...)):
        """Endpoint para segmentar un trilobite en una imagen dada."""

        # Validación del tipo de archivo
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        try:
            contents = await file.read() # Leer el contenido del archivo subido
            img = decode_image(contents) # Decodificar la imagen a un array de NumPy

            # Procesar la imagen usando los servicios de backend
            services = get_services(block=False)
            if services is None:
                return RespuestaError(error=_services_unavailable_error())
            bbox, res_img, error = services.segmentar_trilobite(img)
            if error:
                return RespuestaError(error=error)

            return RespuestaTrilobite(
                imagen_procesada=encode_jpg_base64(res_img),
                bbox=bbox,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))

    @app.post(
        "/segmentar-mascaras/",
        response_model=Union[RespuestaMascaras, RespuestaError],
    )
    async def segmentar_mascaras(
        file: UploadFile = File(...),
        max_mascaras: int = Form(8),
    ):
        """Genera máscaras candidatas para edición manual."""

        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        try:
            contents = await file.read()
            img = decode_image(contents)
            services = get_services(block=False)
            if services is None:
                return RespuestaError(error=_services_unavailable_error())

            masks, preview_img, error = services.segmentar_mascaras_candidatas(
                img, max_masks=max_mascaras
            )
            if error:
                return RespuestaError(error=error)
            if not masks or preview_img is None:
                return RespuestaError(error="No se generaron máscaras candidatas")

            payload_masks = [
                MascaraCandidata(
                    id=m["id"],
                    etiqueta=m["etiqueta"],
                    score=float(m["score"]),
                    area_px=int(m["area_px"]),
                    bbox_xyxy=m["bbox_xyxy"],
                    source=m.get("source"),
                    mascara=encode_mask_base64(m["mask"]),
                )
                for m in masks
            ]

            return RespuestaMascaras(
                imagen_overlay=encode_jpg_base64(preview_img),
                mascaras=payload_masks,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))

    @app.post(
        "/refinar-mascara/",
        response_model=Union[RespuestaRefinarMascara, RespuestaError],
    )
    async def refinar_mascara(
        file: UploadFile = File(...),
        mascara_seleccionada: str = Form(...),
        mascara_id: str = Form("mask_refined"),
        etiqueta: str = Form("Máscara refinada"),
        source: str = Form("manual"),
        prompts_positivos: str = Form("[]"),
        prompts_negativos: str = Form("[]"),
    ):
        """Refina una máscara seleccionada usando prompts positivos/negativos."""

        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        try:
            contents = await file.read()
            img = decode_image(contents)
            selected_mask = decode_mask_base64(mascara_seleccionada)
            positivos = _parse_points(prompts_positivos)
            negativos = _parse_points(prompts_negativos)

            services = get_services(block=False)
            if services is None:
                return RespuestaError(error=_services_unavailable_error())

            refined, preview_img, error = services.refinar_mascara_con_prompts(
                img=img,
                selected_mask=selected_mask,
                positivos=positivos,
                negativos=negativos,
            )
            if error or refined is None or preview_img is None:
                return RespuestaError(error=error or "No se pudo refinar la máscara")

            mask_payload = MascaraCandidata(
                id=mascara_id,
                etiqueta=etiqueta,
                score=float(refined["score"]),
                area_px=int(refined["area_px"]),
                bbox_xyxy=refined["bbox_xyxy"],
                source=source or "manual",
                mascara=encode_mask_base64(refined["mask"]),
            )
            return RespuestaRefinarMascara(
                imagen_overlay=encode_jpg_base64(preview_img),
                mascara=mask_payload,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            return RespuestaError(error=str(exc))

    return app
