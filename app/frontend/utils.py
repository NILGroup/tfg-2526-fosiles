"""Utilidades del frontend para configurar la página y calcular parámetros
de interfaz adaptativos como el ancho del visor."""

from src.metadatos.decodificacion_metadatos import decodificar_metadatos_nombre_archivo

def config_page(st):
    """Configuración inicial de la página de Streamlit con diseño, título e ícono."""
    st.set_page_config(
    layout="wide",
    page_title="triloViT",
    page_icon="🦖"
    )
    st.markdown(
        """
        <style>
        /* Evitar saltos de anchos provocados por el scrollbar */
        .stApp {
            overflow-y: scroll; 
        }
        /* Reducir el padding al mínimo sin ocultar contenido */
        .block-container {
            padding-top: 3rem;
            padding-bottom: 1rem;
        }
        /* Inyectar el título fijo en el encabezado (donde está el menú) */
        .title-header {
            position: fixed;
            top: 0.8rem;
            left: 5rem;
            z-index: 999999;
            font-size: 2.0rem;
            font-weight: bold;
            margin: 0;
            padding: 0;
        }
        </style>
        <div class="title-header">🦖 triloViT</div>
        """,
        unsafe_allow_html=True,
    )

def mostrar_metadatos_archivo(st_module, contenedor, nombre_archivo: str) -> None:
    """Muestra en la UI los metadatos inferidos desde el nombre del archivo."""
    meta = decodificar_metadatos_nombre_archivo(nombre_archivo)
    
    # Función auxiliar para formatear valores, mostrando "-" para valores vacíos o "nan"
    def fmt(val):
        return "-" if val in (None, "") or str(val).strip().lower() == "nan" else val

    with contenedor:
        st_module.caption("Metadatos del nombre de archivo")
        st_module.markdown(
            (
                f"**Excavación:** {fmt(meta.get('excavacion'))} | "
                f"**Profundidad:** {fmt(meta.get('profundidad'))} | "
                f"**Nº trilobite:** {fmt(meta.get('num_trilobite'))} | "
                f"**Nº foto:** {fmt(meta.get('num_foto'))}"
            )
        )