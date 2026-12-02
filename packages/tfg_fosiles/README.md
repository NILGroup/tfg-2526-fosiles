# `tfg_fosiles`

Paquete Python detección y análisis de escalas, morfometría y segmentación de trilobites con Segment Anything Model (SAM). Se desarrolla dentro del mismo repositorio que el resto del proyecto, pero se construye e instala como una librería independiente.

El paquete no está publicado en PyPI. Por ahora se puede instalar desde el directorio del subproyecto o desde el wheel construido localmente.

## Alcance y estructura

La API pública exporta estas clases:

- `DetectorRegla`: detecta la regla en una imagen mediante SAM.
- `AnalizadorRegla`: calcula la escala en píxeles por milímetro a partir de la máscara de una regla.
- `Medidor`: calcula medidas morfométricas de una máscara usando la escala.
- `TrilobiteSegmenter`: proporciona los métodos de segmentación SAM del proyecto.

Las implementaciones y módulos auxiliares incluidos en la distribución están bajo `src/tfg_fosiles/`.

Estructura resumida:

```text
packages/tfg_fosiles/
├── pyproject.toml
├── README.md
├── LICENSE
└── src/
    └── tfg_fosiles/
        ├── __init__.py
        ├── contorno/
        ├── deteccion_regla/
        ├── morfometria/
        └── segmentacion/
```

## Requisitos y dependencias

Las dependencias de SAM y PyTorch son obligatorias en esta versión, por lo que la instalación puede ser grande y tardar, especialmente en equipos sin wheels compatibles.

La dependencia `segment-anything` se declara actualmente mediante una URL Git a su repositorio de GitHub. Instalarla requiere conexión y acceso a Git. La referencia del proyecto no está fijada a un tag o commit, así que las instalaciones futuras pueden obtener una revisión distinta. Antes de publicar en un índice como PyPI habrá que reemplazar o resolver esta dependencia para que la distribución y su metadata sean adecuadas para ese índice.

Los pesos del modelo SAM no forman parte del paquete ni se descargan durante la instalación. Deben descargarse aparte y pasarse al inicializar las clases que usan el modelo.

## Desarrollo desde el repositorio

Para preparar el entorno principal del repositorio, que incluye la app y el paquete local en modo editable:

```bash
uv sync
```

Desde la raíz, se puede comprobar que la API está disponible en ese entorno:

```bash
uv run python -c "from tfg_fosiles import AnalizadorRegla, DetectorRegla, Medidor, TrilobiteSegmenter"
```

El proyecto raíz declara `packages/tfg_fosiles` como una dependencia local editable para que la app siga pudiendo importar los adaptadores bajo `src/`. El subproyecto tiene su propio `pyproject.toml` y declara solo las dependencias de la librería. También se puede preparar un entorno dedicado ejecutando `uv sync` desde `packages/tfg_fosiles/`.

## Construir distribuciones locales

Desde la raíz del repositorio:

```bash
uv build packages/tfg_fosiles --out-dir packages/tfg_fosiles/dist
```

Se generan un wheel y un sdist en `packages/tfg_fosiles/dist/`.

## Instalar y probar el wheel

Para instalar el wheel en un entorno existente, desde la raíz del repositorio:

```bash
uv pip install --python .venv/bin/python packages/tfg_fosiles/dist/tfg_fosiles-0.1.0-py3-none-any.whl
```



## Uso de la API

Las clases se pueden importar desde la API pública:

```python
from tfg_fosiles import (
    AnalizadorRegla,
    DetectorRegla,
    Medidor,
    TrilobiteSegmenter,
)
```

Ejemplo de uso de la regla y la morfometría con una imagen y máscaras ya disponibles:

```python
analizador = AnalizadorRegla()
px_por_mm, num_marcas = analizador.analizar(imagen_rgb, mascara_regla)

medidor = Medidor()
medidas = medidor.calcular_medidas_mascara(mascara_fosil, px_por_mm)
print(medidas["ancho_mm"], medidas["alto_mm"])
```

Para inicializar el detector o segmentador SAM, proporciona la ruta a los pesos descargados:

```python
checkpoint = "/ruta/a/sam_vit_h_4b8939.pth"

detector = DetectorRegla(checkpoint_path=checkpoint)
segmentador = TrilobiteSegmenter(checkpoint_path=checkpoint)
```
