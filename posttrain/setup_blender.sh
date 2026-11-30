#!/usr/bin/env bash
# Cài Blender 5.0 headless + thư viện tính toán cho sandbox (scipy/trimesh/shapely/scikit-image) trên Linux (Colab/A100).
# Dùng: bash posttrain/setup_blender.sh [/opt]   → in ra đường dẫn blender
set -euo pipefail
DEST="${1:-/opt}"
VER=5.0.1
DIR="$DEST/blender-$VER-linux-x64"
if [ ! -x "$DIR/blender" ]; then
  mkdir -p "$DEST"
  curl -fsSL "https://download.blender.org/release/Blender5.0/blender-$VER-linux-x64.tar.xz" | tar -xJ -C "$DEST"
fi
# thư viện hệ thống Blender cần khi chạy headless
PKGS="libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 libxkbcommon0 libsm6"
if command -v apt-get >/dev/null 2>&1; then
  apt-get install -y -qq $PKGS >/dev/null 2>&1 || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq $PKGS >/dev/null 2>&1 || true; }
fi
PY=$(ls "$DIR"/5.0/python/bin/python3* | head -1)
"$PY" -m ensurepip -q >/dev/null 2>&1 || true
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q scipy trimesh shapely scikit-image
"$DIR/blender" -b --factory-startup --python-expr "import scipy, trimesh, shapely, skimage; print('BLENDER_PY_OK')" 2>/dev/null | grep BLENDER_PY_OK
echo "$DIR/blender"
