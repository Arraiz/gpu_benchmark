"""
Benchmark YOLO11m.
Uso: python benchmark.py [--epochs N] [--batch N] [--gpu N] [--dataset NAME]

Datasets disponibles:
  coco128      (default) 128 imágenes COCO, clases conocidas por el modelo
  kortxovision Dataset de herramientas Tknika (705 imágenes, 17 clases)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

DATASETS = {
    "coco128": {
        "yaml": "coco128.yaml",
        "label": "COCO128 (80 clases, 128 imgs)",
        "local_dir": None,
    },
    "kortxovision": {
        "yaml": str(Path("datasets/kortxovision/data.yml").resolve()),
        "label": "kortxovision (17 clases, 705 imgs)",
        "local_dir": Path("datasets/kortxovision"),
    },
    "kortxovision_completo": {
        "yaml": str(Path("datasets/kortxovision_completo/data.yml").resolve()),
        "label": "kortxovision completo (>10k imágenes)",
        "local_dir": Path("datasets/kortxovision_completo"),
    },
}


def list_gpus():
    if not torch.cuda.is_available():
        return []
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append({
            "id": i,
            "name": torch.cuda.get_device_name(i),
            "vram": props.total_memory / 1e9,
            "major": props.major,
            "minor": props.minor,
        })
    return gpus


def select_gpu(gpus):
    print("\n  GPUs disponibles:")
    for g in gpus:
        print(f"  [{g['id']}] {g['name']}  {g['vram']:.1f} GB  SM {g['major']}.{g['minor']}")
    print(f"\n  Selecciona GPU (0-{len(gpus)-1}): ", end="", flush=True)
    choice = input().strip()
    try:
        idx = int(choice)
        if 0 <= idx < len(gpus):
            return idx
    except ValueError:
        pass
    print(f"[!] Opcion invalida: '{choice}'")
    sys.exit(1)


HF_REPOS = {
    "kortxovision": "mikeldiez/kortxovision",
    "kortxovision_completo": "mikeldiez/kortxovision_completo",
}


def ensure_dataset(dataset_key: str):
    ds = DATASETS[dataset_key]
    yaml = Path(ds["yaml"])
    if yaml.exists():
        print(f"Dataset {dataset_key} ya presente.")
        return
    repo_id = HF_REPOS.get(dataset_key)
    if repo_id is None:
        print(f"[!] No hay repo HuggingFace configurado para '{dataset_key}'. Coloca el dataset en {ds['local_dir']} manualmente.")
        sys.exit(1)
    print(f"Descargando {dataset_key} desde HuggingFace ({repo_id})...")
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(ds["local_dir"]),
    )
    print(f"Dataset descargado en {ds['local_dir']}/")


def run_benchmark(epochs: int, batch: int, gpu_id: int, dataset_key: str):
    gpus = list_gpus()
    if gpus and gpu_id < len(gpus):
        gpu = gpus[gpu_id]
        gpu_name = gpu["name"]
        vram = gpu["vram"]
        device = gpu_id
    else:
        gpu_name = None
        vram = 0
        device = "cpu"

    ds = DATASETS[dataset_key]

    print("\n" + "=" * 60)
    print(f"  YOLO11m Benchmark — {ds['label']}")
    print("=" * 60)
    if gpu_name:
        print(f"  GPU   : [{gpu_id}] {gpu_name}")
        print(f"  VRAM  : {vram:.1f} GB")
    else:
        print("  GPU   : NO DISPONIBLE (CPU mode)")
    print(f"  Epochs: {epochs}")
    print(f"  Batch : {'auto' if batch == -1 else batch}")
    print("=" * 60 + "\n")

    if dataset_key == "kortxovision" or dataset_key == "kortxovision_completo":
        ensure_dataset(dataset_key)

    # kortxovision tiene 705 imágenes: batch grande → LR efectivo alto → colapso.
    # Con batch=2 el LR auto escala a ~0.000476 (conservador) y converge bien.
    if batch == -1 and dataset_key == "kortxovision":
        batch = 2

    model = YOLO("yolo11m.pt")

    t0 = time.time()
    results = model.train(
        data=ds["yaml"],
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        amp=True,
        cache=True,
        workers=8,
        project=str(Path(__file__).parent / "runs"),
        name="benchmark",
        exist_ok=True,
        seed=42,
        deterministic=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        patience=15,
        plots=True,
        verbose=False,
    )
    elapsed = time.time() - t0

    save_dir = Path(results.save_dir)
    csv_path = save_dir / "results.csv"

    print("\n" + "=" * 60)
    print("  RESULTADOS FINALES")
    print("=" * 60)
    print(f"  GPU         : [{gpu_id}] {gpu_name or 'CPU'} ({vram:.1f} GB)")
    print(f"  Dataset     : {ds['label']}")
    print(f"  Tiempo total: {elapsed / 60:.1f} min  ({elapsed:.0f} s)")
    print(f"  Epochs      : {epochs}")

    best_map50 = 0.0
    best = last = None
    if csv_path.exists():
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            best = max(rows, key=lambda r: float(r.get("metrics/mAP50(B)", 0).strip() or 0))
            last = rows[-1]
            best_map50 = float(best.get("metrics/mAP50(B)", 0).strip() or 0)

            print(f"\n  {'Epoch':>6}  {'mAP50':>7}  {'mAP50-95':>9}  {'Precision':>10}  {'Recall':>8}")
            print(f"  {'-'*6}  {'-'*7}  {'-'*9}  {'-'*10}  {'-'*8}")

            def row_str(label, r):
                ep  = r.get("                               epoch", r.get("epoch", "?")).strip()
                m50 = float(r.get("metrics/mAP50(B)", 0).strip() or 0)
                m95 = float(r.get("metrics/mAP50-95(B)", 0).strip() or 0)
                p   = float(r.get("metrics/precision(B)", 0).strip() or 0)
                rc  = float(r.get("metrics/recall(B)", 0).strip() or 0)
                return f"  {ep:>6}  {m50:>7.4f}  {m95:>9.4f}  {p:>10.4f}  {rc:>8.4f}  <- {label}"

            print(row_str("mejor", best))
            if last != best:
                print(row_str("ultimo", last))

    best_pt = save_dir / "weights" / "best.pt"
    print("\n  Validando best.pt...")
    val_map50 = val_map = val_inference_ms = None
    if best_pt.exists():
        val_model = YOLO(str(best_pt))
        val_results = val_model.val(
            data=ds["yaml"],
            device=device,
            verbose=False,
        )
        speed = val_results.speed
        val_map50 = val_results.box.map50
        val_map = val_results.box.map
        val_inference_ms = speed["inference"]
        print(f"  Inferencia  : {val_inference_ms:.1f} ms/imagen")
        print(f"  mAP50 final : {val_map50:.4f}")
        print(f"  mAP50-95    : {val_map:.4f}")

    print(f"\n  Pesos guardados en: {best_pt}")
    print("=" * 60 + "\n")

    txt_path = save_dir / "metrics.txt"
    with open(txt_path, "w") as f:
        f.write(f"GPU         : [{gpu_id}] {gpu_name or 'CPU'} ({vram:.1f} GB)\n")
        f.write(f"Dataset     : {ds['label']}\n")
        f.write(f"Epochs      : {epochs}\n")
        f.write(f"Batch       : {'auto' if batch == -1 else batch}\n")
        f.write(f"Tiempo total: {elapsed / 60:.1f} min ({elapsed:.0f} s)\n")
        if best and best_map50:
            ep  = best.get("                               epoch", best.get("epoch", "?")).strip()
            m50 = float(best.get("metrics/mAP50(B)", 0).strip() or 0)
            m95 = float(best.get("metrics/mAP50-95(B)", 0).strip() or 0)
            p   = float(best.get("metrics/precision(B)", 0).strip() or 0)
            rc  = float(best.get("metrics/recall(B)", 0).strip() or 0)
            f.write(f"\nMejor epoch : {ep}\n")
            f.write(f"mAP50       : {m50:.4f}\n")
            f.write(f"mAP50-95    : {m95:.4f}\n")
            f.write(f"Precision   : {p:.4f}\n")
            f.write(f"Recall      : {rc:.4f}\n")
        if val_map50 is not None:
            f.write(f"\nValidacion final (best.pt)\n")
            f.write(f"mAP50       : {val_map50:.4f}\n")
            f.write(f"mAP50-95    : {val_map:.4f}\n")
            f.write(f"Inferencia  : {val_inference_ms:.1f} ms/imagen\n")
    print(f"  Metricas guardadas en: {txt_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLO11m")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--gpu", type=int, default=None,
                        help="Indice de GPU; si se omite y hay varias, pregunta")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), default="coco128",
                        help="Dataset a usar (default: coco128)")
    args = parser.parse_args()

    gpus = list_gpus()

    if not gpus:
        print("[!] No se detectaron GPUs NVIDIA. Corriendo en CPU.")
        run_benchmark(args.epochs, args.batch, 0, args.dataset)
        sys.exit(0)

    if args.gpu is not None:
        gpu_id = args.gpu
    elif len(gpus) == 1:
        gpu_id = 0
    else:
        gpu_id = select_gpu(gpus)

    run_benchmark(args.epochs, args.batch, gpu_id, args.dataset)
