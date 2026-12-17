#!/usr/bin/env bash
# Install Mistral's NemoChonk vLLM fork at the pinned commit, apply our SM8x patches,
# and build a uv venv for 4x RTX 3090 (sm_86). CPU-only step: no GPU is touched.
#
#   NEMO_HOME=~/nemochonk ./scripts/install.sh
#
# Needs: git, uv (https://docs.astral.sh/uv/), internet. About 15 GB with the uv cache.
set -euo pipefail

# ---- settings (override in the environment) ----
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk}             # fork clone (src/), venv/, caches
UV=${UV:-uv}                                         # path to the uv binary
FORK_URL=${FORK_URL:-https://github.com/mistral/Mistral5-NemoChonk-Preview.git}
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3   # the commit our patches are made against
PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2   # same pin as the model card
# -------------------------------------------------

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATCH="$RECIPE_DIR/patches/00-all-sm8x.diff"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$NEMO_HOME/uvcache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$NEMO_HOME/pythons}
mkdir -p "$NEMO_HOME" "$NEMO_HOME/cache/triton" "$NEMO_HOME/logs"
cd "$NEMO_HOME"

# 1. fork at the pinned commit
[ -d src/.git ] || git clone "$FORK_URL" src
git -C src fetch -q origin "$FORK_COMMIT" 2>/dev/null || true
git -C src checkout -q "$FORK_COMMIT"

# 2. our SM8x patches (skip if already applied)
if git -C src apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patches already applied"
else
  git -C src apply "$PATCH"
  echo "patches applied: $(git -C src status --short | wc -l) files changed"
fi

# 3. venv: Python 3.12 + torch 2.14.0 (CUDA 13.0 wheels) + build tools
"$UV" venv --python 3.12 venv
# shellcheck disable=SC1091
source venv/bin/activate
"$UV" pip install "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8" \
  wheel cmake ninja jinja2 "packaging>=24.2" regex build torch==2.14.0
python -c 'import torch; print("TORCH", torch.__version__, torch.version.cuda)'

# 4. the fork, editable, on the precompiled kernels (they carry sm_80 + sm_86 SASS, no CUDA compile)
cd src
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$PRECOMPILED_COMMIT" \
  "$UV" pip install -e . --no-build-isolation
echo INSTALL_DONE
