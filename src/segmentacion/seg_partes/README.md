# Segmentacion de partes del trilobite

Carpeta: `/Users/maria/Dropbox/UCM/TFG/tfg-2526-fosiles/src/segmentacion/seg_partes`

## Objetivo
Separar un trilobite en tres regiones anatomicas:
- cefalon
- torso (torax)
- pigidio

sin entrenar un modelo nuevo, reutilizando la infraestructura ya existente de SAM en el repo.

## Archivos
- `partes_trilobite.py`: modulo principal con la clase `SegmentadorPartesTrilobite`.
- `seg_partes_demo.ipynb`: notebook de ejemplo para pruebas interactivas.
- `resultados/`: overlays de salida generados al procesar imagenes.

## Pipeline
1. Obtener mascara global del trilobite con SAM:
- modo por defecto: `SamPredictor` + box prompt central (`usar_generator=False`)
- alternativo: `SamAutomaticMaskGenerator` (`usar_generator=True`)

2. Limpiar mascara:
- cierre/apertura morfologica
- quedarse con la componente conexa principal

3. Encontrar eje longitudinal con PCA.

4. Construir un perfil de anchura a lo largo del eje y estimar dos limites internos:
- limite cefalon-torso
- limite torso-pigidio

5. Decidir orientacion anterior-posterior con heuristica de anchura en extremos
(cefalon normalmente mas ancho que pigidio).

6. Asignar cada pixel del cuerpo a una de las tres partes.

## Uso rapido
```python
from src.segmentacion.seg_partes import SegmentadorPartesTrilobite

seg = SegmentadorPartesTrilobite(
    checkpoint_path="src/segmentacion/sam_vit_h_4b8939.pth"
)

res = seg.segmentar_partes("data/20151209/q98-41.jpg")
seg.visualizar_resultado(res)
print(res.pixeles_por_parte)
```

## Prueba por lotes
```python
from pathlib import Path
from src.segmentacion.seg_partes import SegmentadorPartesTrilobite

rutas = sorted(Path("data/20151209").glob("*.jpg"))[:5]
seg = SegmentadorPartesTrilobite("src/segmentacion/sam_vit_h_4b8939.pth")

resumen = seg.procesar_lote(
    [str(x) for x in rutas],
    output_dir="src/segmentacion/seg_partes/resultados",
)
print(resumen)
```

## Limitaciones actuales
- Es un metodo heuristico, no una segmentacion semantica entrenada.
- En trilobites fragmentados o con rotacion extrema puede intercambiar cefalon/pigidio.
- Los dos cortes internos dependen de la forma y contraste de la mascara global.

## Siguientes mejoras recomendadas
- Añadir evaluacion cuantitativa con etiquetas de partes.
- Afinar heuristicas por clado (proporciones distintas de cefalon/pigidio).
- Refinar cada parte con prompts SAM dedicados por sub-caja.
