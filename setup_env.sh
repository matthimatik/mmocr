#!/usr/bin/env bash
# Recreate the verified development environment for this MMOCR fork in .venv/.
#
# Verified stack (do not "helpfully" upgrade these; each pin exists for a reason):
#   Python 3.11, torch 2.1.0+cu118, mmcv 2.1.0 (prebuilt cu118 wheel),
#   mmengine 0.10.x, mmdet 3.3.0, numpy 1.26.4, opencv-python 4.9.0.80
#
# Why the pins:
#   - mmcv 2.1.0: requirements/mminstall.txt allows >=2.0.0rc4,<2.2.0; PyPI only
#     ships sdists, so the prebuilt CUDA wheel must come from the OpenMMLab index.
#   - numpy 1.26.4: numpy>=2 breaks torch 2.1 and mmcv 2.1 (compiled against the
#     1.x ABI). Several deps pull numpy 2.x if left unpinned.
#   - opencv-python 4.9.0.80: opencv>=5 requires numpy>=2.
#
# Usage:
#   bash setup_env.sh          # cu118 build (default; the verified GPU stack above)
#   bash setup_env.sh cpu      # same pins with the CPU builds of torch/mmcv, for machines
#                              # without a usable GPU (inference only; verifies the DCN op on CPU)
# Works on Linux and on Windows (Git Bash; venv in .venv/Scripts, mmocr/.mim copied when
# symlinks are not permitted).
#
# Idempotent: safe to re-run; it re-resolves and repairs the environment in place,
# and switches an existing .venv between the cu118 and cpu builds.
set -euo pipefail

VARIANT="${1:-cu118}"
case "$VARIANT" in
    cu118|cpu) ;;
    *) echo "usage: $0 [cu118|cpu]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required (https://docs.astral.sh/uv/). Install it first." >&2
    exit 1
fi

# The uv cache lives on a different filesystem than this repo, so hardlinking
# fails and slows everything down with copy fallbacks.
export UV_LINK_MODE=copy

VENV=".venv"
PY_VERSION="3.11"
TORCH="2.1.0+$VARIANT"
TORCHVISION="0.16.0+$VARIANT"
MMCV="2.1.0"
NUMPY="1.26.4"
OPENCV="4.9.0.80"
MMCV_INDEX="https://download.openmmlab.com/mmcv/dist/$VARIANT/torch2.1.0/index.html"
PYTORCH_INDEX="https://download.pytorch.org/whl/$VARIANT"

venv_python() {
    if [ -x "$VENV/Scripts/python.exe" ]; then echo "$VENV/Scripts/python.exe"; else echo "$VENV/bin/python"; fi
}

if [ ! -x "$(venv_python)" ]; then
    echo "==> Creating $VENV (Python $PY_VERSION)"
    uv venv "$VENV" --python "$PY_VERSION"
else
    echo "==> Reusing existing $VENV"
fi
PY="$(venv_python)"

echo "==> Installing torch $TORCH / torchvision $TORCHVISION ($VARIANT)"
uv pip install -p "$VENV" \
    --index-url "$PYTORCH_INDEX" \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match \
    "torch==$TORCH" "torchvision==$TORCHVISION"

# Install numpy before mmcv/mmdet/mmocr so no resolver sneaks numpy 2.x in.
echo "==> Pinning numpy $NUMPY"
uv pip install -p "$VENV" "numpy==$NUMPY"

# The cpu and cu118 mmcv wheels share one version number, so reinstall explicitly;
# otherwise switching variants would keep the previously installed build.
echo "==> Installing mmcv $MMCV (prebuilt $VARIANT wheel; not on PyPI as a wheel)"
uv pip install -p "$VENV" \
    --find-links "$MMCV_INDEX" \
    --index-strategy unsafe-best-match \
    --reinstall-package mmcv \
    "mmcv==$MMCV"

echo "==> Installing mmengine + mmdet 3.3.0"
uv pip install -p "$VENV" "mmengine>=0.7.0,<1.1.0" "mmdet==3.3.0"

echo "==> Installing openmim + test requirements"
if [ "${OS:-}" = "Windows_NT" ]; then
    # lanms-neo has no Windows wheel and needs MSVC to build; only a few tests use it.
    echo "    (Windows: skipping lanms-neo from requirements/tests.txt)"
    test_reqs=()
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        case "$line" in ''|'#'*|lanms-neo*) ;; *) test_reqs+=("$line") ;; esac
    done < requirements/tests.txt
    uv pip install -p "$VENV" openmim "${test_reqs[@]}"
else
    uv pip install -p "$VENV" openmim -r requirements/tests.txt
fi

echo "==> Installing mmocr (editable) with numpy/opencv pins"
uv pip install -p "$VENV" -e . "numpy==$NUMPY" "opencv-python==$OPENCV"

# `pip install -e .` creates mmocr/.mim via setup.py (editable_wheel), but make
# sure it exists regardless of installer behaviour: the `mim` CLI needs it.
# Symlinks where possible; on Windows without symlink permission the entries are
# copied instead, and those copies are refreshed on every run.
"$PY" - <<'PY'
import os
import os.path as osp
import shutil

repo = osp.dirname(osp.abspath('setup.py'))
mim = osp.join(repo, 'mmocr', '.mim')
names = ('tools', 'configs', 'model-index.yml', 'dicts')
if all(osp.islink(osp.join(mim, n)) for n in names):
    raise SystemExit(0)
os.makedirs(mim, exist_ok=True)
copied = False
for name in names:
    src = osp.join(repo, name)
    dst = osp.join(mim, name)
    if osp.isfile(dst) or osp.islink(dst):
        os.remove(dst)
    elif osp.isdir(dst):
        shutil.rmtree(dst)
    try:
        os.symlink(osp.relpath(src, mim), dst, target_is_directory=osp.isdir(src))
    except OSError:
        copied = True
        if osp.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
print('mmocr/.mim', 'copies (no symlink permission; re-run after config changes)' if copied else 'links', 'ready')
PY

echo "==> Verifying environment"
VARIANT="$VARIANT" "$PY" - <<'PY'
import os
import sys

import cv2
import mmcv
import mmengine
import mmocr
import mmdet
import numpy
import torch
from mmcv.ops import DeformConv2d, ModulatedDeformConv2d

errors = []
variant = os.environ['VARIANT']


def check(label, ok, detail=''):
    line = f"    [{'ok' if ok else 'FAIL'}] {label}"
    if detail:
        line += f' ({detail})'
    print(line)
    if not ok:
        errors.append(label)


print('  Environment:')
check('python', sys.version_info[:2] == (3, 11), sys.version.split()[0])
check('torch', torch.__version__ == f'2.1.0+{variant}', torch.__version__)
check('torchvision', True)
check('mmcv', mmcv.__version__ == '2.1.0', mmcv.__version__)
check('mmengine', True, mmengine.__version__)
check('mmdet', mmdet.__version__ == '3.3.0', mmdet.__version__)
check('mmocr', True, mmocr.__version__)
check('numpy', numpy.__version__ == '1.26.4', numpy.__version__)
check('opencv', cv2.__version__.startswith('4.9.0'), cv2.__version__)
check('mmocr/.mim', __import__('os').path.exists('mmocr/.mim'))

if variant == 'cpu':
    # DBNet++ uses DCNv2 (modulated deformable conv), which mmcv also implements on CPU.
    try:
        x = torch.randn(1, 8, 8, 8)
        out = ModulatedDeformConv2d(8, 8, 3, padding=1)(
            x, torch.randn(1, 18, 8, 8), torch.rand(1, 9, 8, 8))
        check('mmcv DCNv2 op on CPU', out.shape == (1, 8, 8, 8))
    except Exception as e:  # noqa: BLE001
        check('mmcv DCNv2 op on CPU', False, type(e).__name__)
elif torch.cuda.is_available():
    check('cuda available', True, torch.cuda.get_device_name(0))
    try:
        x = torch.randn(1, 8, 8, 8, device='cuda')
        out = DeformConv2d(8, 8, 3, padding=1).cuda()(
            x, torch.randn(1, 18, 8, 8, device='cuda'))
        check('mmcv DCN op on GPU', out.is_cuda and out.shape == (1, 8, 8, 8))
    except Exception as e:  # noqa: BLE001
        check('mmcv DCN op on GPU', False, type(e).__name__)
else:
    check('cuda available', False, 'no GPU visible; check nvidia-smi / drivers '
          '(or use: bash setup_env.sh cpu)')

if errors:
    print(f'\nSETUP FINISHED WITH {len(errors)} FAILED CHECK(S): {errors}')
    raise SystemExit(1)
activate = r'.venv\Scripts\activate' if os.name == 'nt' else 'source .venv/bin/activate'
print(f'\nSetup OK ({variant}). Activate with:  {activate}')
PY
