#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p "$ROOT_DIR/.tools" "$ROOT_DIR/third_party"

UV_BIN="$ROOT_DIR/.tools/uv"
if [ ! -x "$UV_BIN" ]; then
    echo "[setup_xmimic] Installing standalone uv into $ROOT_DIR/.tools ..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$ROOT_DIR/.tools" sh
fi

if [ ! -d "$ROOT_DIR/.venv_xmimic" ]; then
    echo "[setup_xmimic] Creating isolated Python 3.12 virtualenv at $ROOT_DIR/.venv_xmimic ..."
    "$UV_BIN" venv --python 3.12 "$ROOT_DIR/.venv_xmimic"
fi

echo "[setup_xmimic] Installing JAX CUDA 12, MuJoCo Warp, Warp, and XMimic piano dependencies ..."
"$UV_BIN" pip install --python "$ROOT_DIR/.venv_xmimic/bin/python" \
    "jax[cuda12]>=0.12.0" \
    "mujoco==4.1.0" \
    "mujoco-warp==4.1.0" \
    "mujoco-mjx==4.1.0" \
    "warp-lang==1.20.0" \
    "numpy>=2.0" \
    "scipy>=1.13" \
    "pretty_midi>=0.2.10" \
    "trimesh>=4.4" \
    "pillow>=10.0" \
    "matplotlib>=3.9"

if [ ! -d "$ROOT_DIR/third_party/xmimic" ]; then
    echo "[setup_xmimic] Shallow cloning nico-bohlinger/xmimic ..."
    git clone --depth 1 https://github.com/nico-bohlinger/xmimic.git \
        "$ROOT_DIR/third_party/xmimic"
fi

if [ ! -d "$ROOT_DIR/third_party/sharpa-urdf-usd-xml" ]; then
    echo "[setup_xmimic] Shallow cloning sharpa-robotics/sharpa-urdf-usd-xml ..."
    git clone --depth 1 https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git \
        "$ROOT_DIR/third_party/sharpa-urdf-usd-xml"
fi

if [ ! -d "$ROOT_DIR/third_party/robot-descriptions-tianji" ]; then
    echo "[setup_xmimic] Shallow cloning fiveages-sim/robot-descriptions-tianji ..."
    git clone --depth 1 https://github.com/fiveages-sim/robot-descriptions-tianji.git \
        "$ROOT_DIR/third_party/robot-descriptions-tianji"
fi

echo "[setup_xmimic] Verifying JAX CUDA, Warp, and MuJoCo Warp ..."
"$ROOT_DIR/.venv_xmimic/bin/python" -c "
import jax, mujoco, warp, mujoco_warp
print('jax:', jax.__version__, 'devices:', jax.devices())
print('mujoco:', mujoco.__version__, 'warp:', warp.__version__)
print('mujoco_warp:', getattr(mujoco_warp, '__file__', 'ok'))
"
echo "[setup_xmimic] Done! Ensure assets/virtuoso_146dof.xml is built before running xmimic_port/train.py."
