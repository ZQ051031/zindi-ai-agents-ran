#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="${UV:-$HOME/.local/bin/uv}"
PIN=f2b4701ac1b205055d375f43f87c8144cf4df237
export GIULIA_ROOT="${GIULIA_ROOT:-$ROOT/third_party/OpenGiuliaSLS}"
export SHADOWING_FILES="${SHADOWING_FILES:-$ROOT/third_party/shadowing}"
export GIULIA_PYTHON="${GIULIA_PYTHON:-$ROOT/third_party/giulia-venv/bin/python}"
mkdir -p "$ROOT/third_party"
if [[ ! -e "$GIULIA_ROOT" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/giulia-open-lab/OpenGiuliaSLS.git "$GIULIA_ROOT"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$GIULIA_ROOT" checkout --detach "$PIN"
elif [[ "$(git -C "$GIULIA_ROOT" rev-parse HEAD)" != "$PIN" ]]; then
    echo "Existing GIULIA_ROOT is not pinned to $PIN; refusing to modify it." >&2
    exit 1
fi
if [[ ! -x "$GIULIA_PYTHON" ]]; then
    "$UV" venv --python 3.11 "$(dirname "$(dirname "$GIULIA_PYTHON")")"
fi
# The pinned pyproject references an absent requirements.txt. Use the upstream
# installer dependency list, pinned to the verified ~/giulia-venv versions.
"$UV" pip install --python "$GIULIA_PYTHON" \
    'sionna==2.0.1' 'torch==2.15.0' 'numpy==2.4.6' 'scipy==1.17.1' \
    'pandas==3.0.3' 'scikit-learn==1.9.0' 'matplotlib==3.11.0' \
    'seaborn==0.13.2' 'shapely==2.1.2' 'geopandas==1.1.4' 'pyproj==3.7.2' \
    'trimesh[easy]==4.12.2' 'mitsuba==3.8.0' 'astropy==8.0.1' 'itur==0.4.0' \
    'pyarrow==25.0.0' 'pyyaml==6.0.3' 'psutil==7.2.2' \
    'nvidia-ml-py==13.610.43' 'tqdm==4.68.4' 'requests==2.34.2' \
    'tomlkit==0.15.2' 'rich==15.0.0' 'colorlog==6.12.0'
# The generator skips existing files: official maps are never overwritten.
"$GIULIA_PYTHON" "$ROOT/scripts/generate_shadowing_maps.py" --out "$SHADOWING_FILES"
printf '\nSetup complete. Export these in your shell:\n'
printf 'export GIULIA_ROOT=%q\nexport SHADOWING_FILES=%q\nexport GIULIA_PYTHON=%q\n' \
    "$GIULIA_ROOT" "$SHADOWING_FILES" "$GIULIA_PYTHON"
