#!/usr/bin/env bash
# Run the local checkout without modifying the active Python environment.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${T1_PYTHON:-}" ]]; then
    for python_path in "$root/.venv-t1/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python" \
        "$HOME/mjlab_ws/t1_foothold/.venv/bin/python" "$root/.venv/bin/python"; do
        if [[ -x "$python_path" ]]; then T1_PYTHON="$python_path"; break; fi
    done
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
case "${1:-}" in
    train|eval)
        module=train
        if [[ "$1" = eval ]]; then module=evaluate; fi
        shift
        exec "${T1_PYTHON:-python3}" -m "forget_me_not.t1.$module" "$@"
        ;;
    test) exec "${T1_PYTHON:-python3}" -m unittest discover -s "$root/forget_me_not/t1" -t "$root" -v ;;
    *) echo "Usage: $0 {train|eval|test} [arguments]. See T1.md for examples." >&2; exit 2 ;;
esac
