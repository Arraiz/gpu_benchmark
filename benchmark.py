"""
Benchmark YOLO11m con dataset kortxovision.
Uso: python benchmark.py [--epochs N] [--batch N] [--gpu N]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from ultralytics import YOLO

DATASET_DIR = Path("datasets/kortxovision")
DATA_YAML = DATASET_DIR / "data.yml"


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


def is_blackwell(gpu_id):
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(gpu_id).major >= 12


def download_dataset():
    if DATA_YAML.exists():
        print("Dataset ya presente, saltando descarga.")
        return
    print("Descargando kortxovision desde HuggingFace (~337 MB)...")
    snapshot_download(
        repo_id="mikeldiez/kortxovision",
        repo_type="dataset",
        local_dir=str(DATASET_DIR),
    )
    print(f"Dataset descargado en {DATASET_DIR}/")


def run_benchmark(epochs: int, batch: int, gpu_id: int):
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

    print("\n" + "=" * 60)
    print("  YOLO11m Benchmark — kortxovision (17 clases)")
    print("=" * 60)
    if gpu_name:
        print(f"  GPU   : [{gpu_id}] {gpu_name}")
        print(f"  VRAM  : {vram:.1f} GB")
    else:
        print("  GPU   : NO DISPONIBLE (CPU mode)")
    print(f"  Epochs: {epochs}")
    print(f"  Batch : {'auto' if batch == -1 else batch}")
    print("=" * 60 + "\n")

    if is_blackwell(gpu_id):
        # Bug en cuDNN 91900 con SM 12.0: gradientes incorrectos con TF32
        torch.backends.cudnn.allow_tf32 = False
        print("[!] Blackwell detectado: TF32 desactivado (workaround cuDNN bug)\n")

    download_dataset()

    model = YOLO("yolo11m.pt")

    t0 = time.time()
    results = model.train(
        data=str(DATA_YAML.resolve()),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        amp=True,
        cache=True,
        workers=8,
        project="runs",
        name="benchmark_kortxo",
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
    print(f"  Tiempo total: {elapsed / 60:.1f} min  ({elapsed:.0f} s)")
    print(f"  Epochs      : {epochs}")

    best_map50 = 0.0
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
    if best_pt.exists():
        val_model = YOLO(str(best_pt))
        val_results = val_model.val(
            data=str(DATA_YAML.resolve()),
            device=device,
            verbose=False,
        )
        speed = val_results.speed
        print(f"  Inferencia  : {speed['inference']:.1f} ms/imagen")
        print(f"  mAP50 final : {val_results.box.map50:.4f}")
        print(f"  mAP50-95    : {val_results.box.map:.4f}")

    print(f"\n  Pesos guardados en: {best_pt}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLO11m kortxovision")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--gpu", type=int, default=None,
                        help="Indice de GPU; si se omite y hay varias, pregunta")
    args = parser.parse_args()

    gpus = list_gpus()

    if not gpus:
        print("[!] No se detectaron GPUs NVIDIA. Corriendo en CPU.")
        run_benchmark(args.epochs, args.batch, 0)
        sys.exit(0)

    if args.gpu is not None:
        gpu_id = args.gpu
    elif len(gpus) == 1:
        gpu_id = 0
    else:
        gpu_id = select_gpu(gpus)

    run_benchmark(args.epochs, args.batch, gpu_id)
