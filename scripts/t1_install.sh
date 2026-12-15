#!/usr/bin/env bash
# Standalone Linux setup. The T1 entry points run directly from this checkout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "$#:${1:-}" in
    1:cpu) device=cpu ;;
    1:cu128) device=cuda ;;
    *) echo "Usage: bash scripts/t1_install.sh {cu128|cpu}" >&2; exit 2 ;;
esac
envdir="$PWD/.venv-t1"
python="$envdir/bin/python"
if [[ -L "$envdir" || ( -e "$envdir" && ( ! -f "$envdir/pyvenv.cfg" || ! -x "$python" ) ) ]]; then
    echo "Expected a project-local virtual environment or no directory at $envdir" >&2
    exit 1
fi

torch="torch==2.9.0+$1"
deps=("mujoco==3.8.0" "numpy>=1.26,<3" "PyYAML>=6,<7" "tensorboard==2.22.0")
if command -v uv >/dev/null; then
    if [[ ! -x "$python" ]]; then uv venv --python 3.12 "$envdir"; fi
    export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
    uv pip install --python "$python" --torch-backend "$1" "$torch" "${deps[@]}"
else
    if [[ ! -x "$python" ]]; then
        for candidate in python3.12 python3.11 python3.13 python3; do
            if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))'; then
                "$candidate" -m venv "$envdir"
                break
            fi
        done
    fi
    if [[ ! -x "$python" ]]; then
        echo "Install uv or Python 3.11–3.13 with venv and pip." >&2
        exit 1
    fi
    export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-180}"
    "$python" -m pip install --index-url "https://download.pytorch.org/whl/$1" "$torch"
    "$python" -m pip install "${deps[@]}"
fi
"$python" -m forget_me_not.t1.doctor --device "$device"
