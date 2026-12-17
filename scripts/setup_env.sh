#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p "$ROOT_DIR/.tools" "$ROOT_DIR/third_party" "$ROOT_DIR/assets"

UV_BIN="$ROOT_DIR/.tools/uv"
if [ ! -x "$UV_BIN" ]; then
    echo "[setup] Installing standalone uv into $ROOT_DIR/.tools ..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$ROOT_DIR/.tools" sh
fi

echo "[setup] uv version: $("$UV_BIN" --version)"

if [ ! -d "$ROOT_DIR/.venv" ]; then
    echo "[setup] Creating Python 3.12 virtualenv at $ROOT_DIR/.venv ..."
    "$UV_BIN" venv --python 3.12 "$ROOT_DIR/.venv"
fi

echo "[setup] Installing CUDA PyTorch for Blackwell (cu128) ..."
"$UV_BIN" pip install --python "$ROOT_DIR/.venv/bin/python" \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch torchvision

echo "[setup] Installing MuJoCo, Warp, MuJoCo Warp, and project dependencies ..."
"$UV_BIN" pip install --python "$ROOT_DIR/.venv/bin/python" \
    "numpy>=1.26,<2.3" \
    "scipy>=1.13" \
    "mujoco>=3.2.7" \
    "warp-lang>=1.7.0" \
    "mujoco-warp" \
    "pretty_midi>=0.2.10" \
    "imageio[ffmpeg]>=2.34" \
    "pyyaml>=6.0" \
    "tqdm>=4.66" \
    "pytest>=8.0" \
    "trimesh>=4.4" \
    "protobuf>=4.25"

echo "[setup] Installing robopianist (no-deps fallback if needed) ..."
if ! "$UV_BIN" pip install --python "$ROOT_DIR/.venv/bin/python" "robopianist" 2>/dev/null; then
    echo "[setup] robopianist had strict dep constraints on Py3.12; installing --no-deps plus music deps ..."
    "$UV_BIN" pip install --python "$ROOT_DIR/.venv/bin/python" --no-deps robopianist || true
    "$UV_BIN" pip install --python "$ROOT_DIR/.venv/bin/python" note-seq || true
fi

echo "[setup] Installing virtuoso-sharpa editable ..."
"$UV_BIN" pip install --python "$ROOT_DIR/.venv/bin/python" --no-deps -e "$ROOT_DIR"

if [ ! -d "$ROOT_DIR/third_party/sharpa-urdf-usd-xml" ]; then
    echo "[setup] Shallow cloning sharpa-robotics/sharpa-urdf-usd-xml ..."
    git clone --depth 1 https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git \
        "$ROOT_DIR/third_party/sharpa-urdf-usd-xml"
fi

if [ ! -d "$ROOT_DIR/third_party/robot-descriptions-tianji" ]; then
    echo "[setup] Shallow cloning fiveages-sim/robot-descriptions-tianji ..."
    git clone --depth 1 https://github.com/fiveages-sim/robot-descriptions-tianji.git \
        "$ROOT_DIR/third_party/robot-descriptions-tianji"
fi

echo "[setup] Verifying CUDA PyTorch, MuJoCo, and MuJoCo Warp ..."
"$ROOT_DIR/.venv/bin/python" -c "
import torch, mujoco, warp, mujoco_warp
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))
x = torch.randn(4, 4, device='cuda') @ torch.randn(4, 4, device='cuda')
print('cuda matmul ok:', x.shape)
print('mujoco:', mujoco.__version__)
print('warp:', warp.__version__)
print('mujoco_warp:', getattr(mujoco_warp, '__file__', 'ok'))
"
echo "[setup] Done!"
