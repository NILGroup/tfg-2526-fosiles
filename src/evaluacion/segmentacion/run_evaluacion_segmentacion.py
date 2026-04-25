"""Script CLI simple para ejecutar evaluacion de segmentacion por partes."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluacion.segmentacion.etiquetas_segmentacion import LabelStudioSegmentationLoader
from src.evaluacion.segmentacion.evaluacion_segmentacion import evaluar_segmentacion_partes, resumir_metricas


def main() -> None:
    labels_dir = PROJECT_ROOT / "src" / "evaluacion" / "segmentacion" / "etiquetas_segmentacion"
    metadata_csv = PROJECT_ROOT / "src" / "metadatos" / "metadatos_imagenes.csv"

    loader = LabelStudioSegmentationLoader(str(labels_dir), str(metadata_csv))
    samples = loader.load()

    print(f"Muestras cargadas: {len(samples)}")

    output = evaluar_segmentacion_partes(
        samples=samples,
        checkpoint_path=str(PROJECT_ROOT / "models" / "sam_vit_h_4b8939.pth"),
    )

    print("\nResumen IoU por clase:")
    print(resumir_metricas(output.df_por_clase).to_string(index=False))

    out_dir = PROJECT_ROOT / "src" / "evaluacion" / "segmentacion"
    output.df_por_clase.to_csv(out_dir / "resultados_iou_por_clase.csv", index=False)
    output.df_por_imagen.to_csv(out_dir / "resultados_iou_por_imagen.csv", index=False)
    print("\nResultados guardados en CSV.")


if __name__ == "__main__":
    main()
