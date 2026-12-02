# Segmentación y morfometría de fósiles de trilobites mediante inteligencia artificial
Trabajo de Fin de Grado en Ingeniería de Datos e Inteligencia Artificial

Facultad de Informática, Universidad Complutense de Madrid


## Créditos
Autoras:
- Carmen Fernández González
- María Romero Huertas
- Carlota Sazalar Martín
- Yushan Yang Xu

Directores:
- Antonio Fernando García Sevilla
- Antonio Alejandro Sánchez Ruiz-Granados


## Objetivo del proyecto  
El objetivo principal de este trabajo es desarrollar un sistema basado en visión por computador para la segmentación y medición precisa de fósiles de trilobites, facilitando el trabajo del paleontólogo mediante la integración de un modelo de segmentación para el análisis de estructuras anatómicas y de técnicas de calibración de escala para el análisis morfométrico.

## Estructura del repositorio
- `app/`: contiene el código de la aplicación.
- `src/`: módulos Python con la implementación del trabajo. También hay *notebooks* para experimentación y evaluación.
- `data/`: directorio donde se almacenan las imágenes descargadas.
- `models/`: directorio donde se descargan los pesos del modelo SAM.

## Tecnologías principales
Este proyecto se ha desarrollado haciendo uso de las siguientes herramientas y librerías principales:
- **[Python](https://www.python.org/):** lenguaje de programación principal empleado.
- **[uv](https://docs.astral.sh/uv/):** Herramienta empleada para la gestión eficiente y reproducible de entornos virtuales y dependencias.
- **[Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything):** modelo fundacional de inteligencia artificial desarrollado por Meta, utilizado como base para la segmentación de imágenes.
- **[PyTorch](https://pytorch.org/) y [OpenCV](https://opencv.org/):** librerías fundamentales para las operaciones subyacentes de IA y funciones de visión artificial.
- **[FastAPI](https://fastapi.tiangolo.com/):** *framework* empleado para la construcción de la API de procesamiento e inferencia.
- **[Streamlit](https://streamlit.io/):** *framework* para la interfaz de usuario interactiva (*frontend*) enfocada en la validación y análisis de los datos.

## Instalación
A continuación se detallan los pasos necesarios para instalar y ejecutar este proyecto en cualquier máquina local.

### Prerrequisitos

En primer lugar, es necesario tener instaladas las siguientes herramientas:

- **[Git](https://git-scm.com/)**
- **[Python >=3.13](https://www.python.org/downloads/)**
- **[uv >=0.9.9](https://docs.astral.sh/uv/getting-started/)** 

### Clonar el repositorio
Por ejemplo, por medio de SSH:
```
git clone git@github.com:NILGroup/tfg-2526-fosiles.git
```

### Entorno virtual
Para inicializar el entorno virtual con todas las dependencias necesarias automáticamente, ejecutar:
```
cd tfg-2526-fosiles
uv sync
```

### Descarga del dataset
El dataset de imágenes está disponible en Google Drive. Para descargarlo localmente:
```
uv run src/utils/descarga_datos_drive.py
```
Tras la ejecución, los datos estarán disponibles en el directorio `src/data`.


### Descarga de los pesos del modelo SAM
Para poder inicializar el modelo, es necesario descargar sus pesos preentrenados (_checkpoints_). Durante el desarrollo del trabajo se ha utilizado la versión ViT-H (Vision Transformer Huge) SAM model, que corresponde al modelo por defecto, y es la más potente y de mayor tamaño. Se puede encontrar más información sobre ello en la documentación del [repositorio de SAM](https://github.com/facebookresearch/segment-anything?tab=readme-ov-file#model-checkpoints).

Para descargar los pesos automáticamente, ejecutar:
```
uv run src/utils/descarga_pesos_sam.py
```
Tras la ejecución, los pesos estarán disponibles en el directorio `src/models`.

## Ejecución de la aplicación interactiva

La aplicación puede utilizarse mediante acceso al servidor de la UCM en el que está desplegada, o ejecutándose en modo desarrollador de forma local.

### Acceso a la aplicación desplegada
La aplicación se encuentra desplegada y es accesible (requiere conexión previa a la VPN de la UCM) a través del siguiente enlace:
[https://idril.fdi.ucm.es/2526-fosiles/api/](https://idril.fdi.ucm.es/2526-fosiles/api/)

### Ejecución local
Para lanzar la API y la interfaz de forma local con un solo comando:
```
uv run app/run_app.py
```

Para lanzarlas por separado, en primer lugar es necesario iniciar la API:
```
fastapi dev app/main.py
```
Después, en otra terminal, se inicia la interfaz. La app podrá visualizarse desde la dirección indicada en la terminal al iniciar la interfaz, por defecto `localhost:8501`.
```
streamlit run app/ui.py
```

## Reutilización como paquete Python
El repositorio incluye como subproyecto la librería `tfg_fosiles`. Consulta el [README de la librería](./packages/tfg_fosiles/README.md) para conocer su instalación y construcción local.

## Protocolo de *commits* en GitHub  
Con el objetivo de mantener un historial coherente, legible y útil, los mensajes de *commit* seguirán las siguientes directrices basadas en *Durán (2021)*:
- El mensaje deberá completar la frase: *“Si aplico este commit, entonces este commit…”* (e.g. "Actualiza el README")
- No se usará punto final ni puntos suspensivos
- Se usarán como máximo 50 carácteres para el mensaje principal
- Cuando sea necesario, se incluirá información adicional en el cuerpo del commit

## Referencias
- *Durán (2021). Buenas prácticas para escribir commits en Git. Midudev.* https://midu.dev/buenas-practicas-escribir-commits-git/
