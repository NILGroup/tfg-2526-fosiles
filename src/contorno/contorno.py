"""Adaptador de compatibilidad para el módulo contorno del paquete."""

from tfg_fosiles.contorno.contorno import (
    ajustar_formato_mascara,
    algoritmo_contorno,
    filtrar_contorno,
    limpieza_morfologica,
    mostrar_contorno,
    obtener_contorno,
    suavizar_contorno,
)

__all__ = [
    "ajustar_formato_mascara",
    "algoritmo_contorno",
    "filtrar_contorno",
    "limpieza_morfologica",
    "mostrar_contorno",
    "obtener_contorno",
    "suavizar_contorno",
]
