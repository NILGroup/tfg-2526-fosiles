"""Punto de entrada de FastAPI: instancia la aplicación importando la factoría del backend."""

from app.backend.api import create_app


app = create_app()