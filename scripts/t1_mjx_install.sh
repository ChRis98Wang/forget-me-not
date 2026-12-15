#!/usr/bin/env bash
# Keep the original .venv-t1 and the upstream Holosoma installation untouched.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dest="$PWD/.venv-t1-mjx"
py="$dest/bin/python"
if [[ -L "$dest" || ( -e "$dest" && ( ! -f "$dest/pyvenv.cfg" || ! -x "$py" ) ) ]]; then
    echo "Expected a project-local venv or no directory at $dest" >&2
    exit 1
fi
command -v patch >/dev/null || { echo "Install the patch command first" >&2; exit 1; }
deps=("numpy>=1.26,<2.4" "PyYAML>=6,<7" "tensorboard==2.22.0"
      "jax[cuda12]==0.7.2" "mujoco==3.12.0" "mujoco-mjx==3.12.0"
      "mujoco-warp==3.12.0" "warp-lang==1.16.0")
if command -v uv >/dev/null; then
    if [[ ! -x "$py" ]]; then uv venv --python 3.12 "$dest"; fi
    export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
    uv pip install --link-mode copy --python "$py" --torch-backend cu128 'torch==2.9.0+cu128' "${deps[@]}"
    uv pip check --python "$py"
else
    if [[ ! -x "$py" ]]; then python3.12 -m venv "$dest"; fi
    export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-300}"
    "$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.0+cu128'
    "$py" -m pip install 'torch==2.9.0+cu128' "${deps[@]}"
    "$py" -m pip check
fi
# Apply the upstream fix to both installed copies, including the one used by MJX.
fix="$PWD/patches/mujoco_warp-3.12.0-stable-affine.patch"
site=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for pkg in "$site/mujoco/mjx/third_party/mujoco_warp" "$site/mujoco_warp"; do
    if ! patch --dry-run -R -fs -p1 -d "$pkg" < "$fix" >/dev/null; then
        patch --dry-run -fs -p1 -d "$pkg" < "$fix"
        patch -fs -p1 -d "$pkg" < "$fix"
    fi
    patch --dry-run -R -fs -p1 -d "$pkg" < "$fix"
done
"$py" -c 'import jax, torch, mujoco, warp; from mujoco import mjx; print("MJX-Warp installed", mujoco.__version__, warp.__version__, jax.__version__, torch.__version__)'
echo "Select a GPU and run ./t1.sh doctor --device cuda --engine mjx-warp"
