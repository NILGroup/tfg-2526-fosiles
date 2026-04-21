"""Utilidades del frontend para configurar la página y calcular parámetros
de interfaz adaptativos como el ancho del visor."""

from src.metadatos.decodificacion_metadatos import decodificar_metadatos_nombre_archivo

def config_page(st):
    """Configuración inicial de la página de Streamlit con diseño, título e ícono."""
    st.set_page_config(
    layout="wide",
    page_title="TFG Fósiles",
    page_icon="🦖"
    )
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("TFG Fósiles")

def mostrar_metadatos_archivo(st_module, contenedor, nombre_archivo: str) -> None:
    """Muestra en la UI los metadatos inferidos desde el nombre del archivo."""
    meta = decodificar_metadatos_nombre_archivo(nombre_archivo)
    with contenedor:
        st_module.caption("Metadatos del nombre de archivo")
        st_module.markdown(
            (
                f"**Excavación:** {meta['excavacion']} | "
                f"**Profundidad:** {meta['profundidad']} | "
                f"**Nº trilobite:** {meta['num_trilobite']} | "
                f"**Nº foto:** {meta['num_foto']}"
            )
        )