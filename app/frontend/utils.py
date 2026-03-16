"""Utilidades del frontend para configurar la página y calcular parámetros
de interfaz adaptativos como el ancho del visor."""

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
