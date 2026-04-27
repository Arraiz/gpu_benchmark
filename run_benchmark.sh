#!/bin/bash
set -e

VENV=".venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── 1. uv ────────────────────────────────────────────────────────────────────
if ! command -v uv &>/dev/null; then
    echo "[+] Instalando uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# ── 2. venv ──────────────────────────────────────────────────────────────────
if [ ! -f "$VENV/bin/python" ]; then
    echo "[+] Creando entorno virtual con uv..."
    uv venv "$VENV" --python 3.12
else
    echo "[✓] Entorno virtual ya existe."
fi

PYTHON="$VENV/bin/python"

# ── 3. PyTorch con CUDA correcta ─────────────────────────────────────────────
if ! $PYTHON -c "import torch; assert torch.cuda.is_available()" &>/dev/null; then
    echo "[+] Detectando versión de CUDA..."
    CUDA_VER=$(nvidia-smi 2>/dev/null | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+" | tr -d '.' | cut -c1-3 || echo "")

    if [ -z "$CUDA_VER" ]; then
        echo "[!] No se detectó GPU NVIDIA. Instalando PyTorch CPU..."
        uv pip install --python "$PYTHON" torch torchvision
    else
        # Mapear versión CUDA a índice de wheels de PyTorch
        case "$CUDA_VER" in
            128|129|130) TORCH_CUDA="cu128" ;;
            126|127)     TORCH_CUDA="cu126" ;;
            124|125)     TORCH_CUDA="cu124" ;;
            121|122|123) TORCH_CUDA="cu121" ;;
            118|119|120) TORCH_CUDA="cu118" ;;
            *)           TORCH_CUDA="cu128" ;;  # fallback al más reciente
        esac
        echo "[+] CUDA $CUDA_VER detectada → instalando torch con $TORCH_CUDA..."
        uv pip install --python "$PYTHON" \
            torch torchvision \
            --extra-index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
    fi
else
    echo "[✓] PyTorch+CUDA ya instalado."
fi

# ── 4. Resto de dependencias ──────────────────────────────────────────────────
if ! $PYTHON -c "import ultralytics, huggingface_hub" &>/dev/null; then
    echo "[+] Instalando dependencias..."
    uv pip install --python "$PYTHON" -r requirements.txt
else
    echo "[✓] Dependencias ya instaladas."
fi

# ── 5. Modelo base ────────────────────────────────────────────────────────────
if [ ! -f "yolo11m.pt" ]; then
    echo "[+] Descargando yolo11m.pt..."
    $PYTHON -c "from ultralytics import YOLO; YOLO('yolo11m.pt')"
else
    echo "[✓] yolo11m.pt ya presente."
fi

# ── 6. Benchmark ─────────────────────────────────────────────────────────────
echo ""
echo "[+] Lanzando benchmark..."
$PYTHON benchmark.py "$@"
