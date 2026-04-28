# YOLO11m GPU Benchmark

Entrena YOLO11m y mide mAP50, mAP50-95, precisión, recall y velocidad de inferencia en cualquier GPU NVIDIA.

## Setup rápido

```bash
bash run_benchmark.sh
```

El script instala `uv`, crea el venv, detecta la versión de CUDA e instala PyTorch + ultralytics automáticamente.

## Uso

```bash
source .venv/bin/activate

# Dataset estándar (recomendado para comparar GPUs)
python benchmark.py

# Dataset de herramientas Tknika
python benchmark.py --dataset kortxovision

# Opciones
python benchmark.py --dataset coco128 --epochs 50 --gpu 0
python benchmark.py --dataset kortxovision --epochs 15 --gpu 1
```

| Argumento | Default | Descripción |
|-----------|---------|-------------|
| `--dataset` | `coco128` | `coco128` o `kortxovision` |
| `--epochs` | `50` | Número de epochs |
| `--batch` | auto | Batch size (ver nota abajo) |
| `--gpu` | auto | Índice de GPU; pregunta si hay varias |

Los resultados se guardan en `runs/benchmark/metrics.txt`.

## Datasets

### coco128 (default)
128 imágenes del dataset COCO original, 80 clases. Se descarga automáticamente (~26 MB). Como YOLO11m fue preentrenado en COCO, el modelo ya conoce estas clases y converge desde el primer epoch.

**Referencia:** mAP50 ≈ 0.77 en una A800 40GB (16 epochs, early stopping).

### kortxovision
Dataset de detección de herramientas de Tknika: 17 clases, 705 imágenes. Se descarga automáticamente desde HuggingFace (~337 MB).

**Referencia:** mAP50 ≈ 0.45 en una A800 40GB (15 epochs).

## Nota crítica: batch size en kortxovision

**No uses `--batch` grande con kortxovision.** El script ya lo gestiona automáticamente (fuerza `batch=2`), pero si lo sobreescribes manualmente con un valor alto el modelo no convergerá.

**Por qué:** ultralytics escala el learning rate según `lr = lr0 × batch / 64`. Con batch grande (≥8) en un dataset pequeño de 705 imágenes, el LR efectivo destruye los pesos preentrenados desde el epoch 2 y mAP cae a 0. Con `batch=2`, el LR auto-seleccionado es ~0.000476, suficientemente conservador para que el fine-tuning funcione.

Este problema **no tiene nada que ver con la GPU ni la precisión (fp16/bf32)**. Ocurre igual en una RTX 4070 de 6 GB que en una A800 de 40 GB.

## Resultados de referencia

| GPU | Dataset | Epochs | mAP50 | mAP50-95 | Inferencia |
|-----|---------|--------|-------|----------|------------|
| A800 40GB | coco128 | 16 (early stop) | 0.776 | 0.606 | 4.6 ms/img |
| A800 40GB | kortxovision | 15 | 0.449 | 0.314 | 4.6 ms/img |
| RTX 4070 6GB | kortxovision | 15 | ~0.47 | ~0.30 | — |

## Estructura

```
gpu_benchmark/
├── benchmark.py        # Script principal
├── run_benchmark.sh    # Setup automático de entorno
├── requirements.txt    # ultralytics, huggingface_hub
├── yolo11m.pt          # Pesos preentrenados YOLO11m
├── datasets/
│   └── kortxovision/   # Descargado automáticamente
└── runs/
    └── benchmark/
        ├── metrics.txt     # Resumen de la última ejecución
        ├── results.csv     # Métricas por epoch
        └── weights/
            └── best.pt     # Mejor modelo entrenado
```

## Requisitos

- Python 3.10+
- GPU NVIDIA con drivers actualizados
- CUDA 11.8+ (el script detecta la versión automáticamente)
- ~2 GB de disco para pesos y datasets
