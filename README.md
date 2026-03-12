# TFG 2025–2026: Análisis y clasificación de fósiles con IA


## Créditos
Integrantes del grupo:
- Carmen Fernández González
- María Romero Huertas
- Carlota Sazalar Martín
- Yushan Yang Xu

Tutores:
- Antonio F. García Sevilla
- Antonio Alejandro Sánchez Ruiz-Granados


## Objetivo del proyecto  
Este repositorio contiene el desarrollo del TFG centrado en la aplicación de técnicas de **Inteligencia Artificial**, especialmente *Computer Vision*, para el análisis y clasificación de fósiles.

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
Tras la ejecución los datos estarán disponibles en el directorio `src/data`.


### Descarga de los pesos del modelo SAM
Para poder inicializar el modelo, es necesario descargar sus pesos preentrenados (checkpoints). Se puede encontrar más información sobre ello en el [repositorio de segment-anything](https://github.com/facebookresearch/segment-anything?tab=readme-ov-file#model-checkpoints).

Para descargar los pesos automáticamente, ejecutar:
```
uv run src/utils/descarga_pesos_sam.py
```
Tras la ejecución los datos estarán disponibles en el directorio `src/models`.

## Ejecución de la app
Para lanzar la API y la interfaz con un solo comando:
```
uv run app/run_app.py
```

Para lanzarlas por separado, en primer lugar es necesario iniciar la API:
```
fastapi dev app/main.py
```
Después, en otra terminal, se inicia la interfaz. La app podrá visualizarse desde la dirección indicada en la terminal al iniciar la interfaz, por ejemplo `http://localhost:8501`.
```
streamlit run app/ui.py
```

## Protocolo de *commits* en GitHub  
Con el objetivo de mantener un historial coherente, legible y útil, los mensajes de *commit* seguirán las siguientes directrices basadas en *Durán (2021)*:
- El mensaje deberá completar la frase: *“Si aplico este commit, entonces este commit…”* (e.g. "Actualiza el README")
- No se usará punto final ni puntos suspensivos
- Se usarán como máximo 50 carácteres para el mensaje principal
- Cuando sea necesario, se incluirá información adicional en el cuerpo del commit

## Referencias
- *Durán (2021). Buenas prácticas para escribir commits en Git. Midudev.* https://midu.dev/buenas-practicas-escribir-commits-git/
