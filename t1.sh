#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
smoke=0
if [[ "$command" == lab ]]; then
    # Keep the Lab runtime independent of a previously activated MJX installation.
    unset PYTHONPATH PYTHONHOME VIRTUAL_ENV T1_PYTHON
    export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1
    task="${1:-help}"
    if [[ $# -gt 0 ]]; then shift; fi
    if [[ "$task" == smoke ]]; then
        smoke=1
        task=toys-velocity  # Preserve the original no-argument probe.
        if [[ $# -gt 0 && "$1" != -* ]]; then
            case "$1" in
                bridge|toys|toys-distill|toys-velocity|stairs-velocity) task="$1"; shift ;;
                *) echo "Expected smoke bridge, toys, toys-distill, stairs-velocity or toys-velocity" >&2; exit 2 ;;
            esac
        fi
    fi
    case "$task" in
        doctor|install|probe) exec python3 -I "$root/tools/t1_lab31.py" "$task" "$@" ;;
        bench)
            python="$root/.venv-t1-lab31/bin/python"
            if [[ ! -x "$python" ]]; then echo "Run ./t1.sh lab install first" >&2; exit 2; fi
            exec "$python" -I "$root/tools/t1_tof_bench.py" "$@" ;;
        toys-distill|toys-distill-scale|toys-distill-play|toys-distill-plan)
            module=distill
            if [[ "$task" == toys-distill-scale ]]; then module=distill_scale; fi
            if [[ "$task" == toys-distill-play ]]; then module=distill_play; fi
            if [[ "$task" == toys-distill-plan ]]; then module=distill_plan; fi
            if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
                exec python3 -I "$root/forget_me_not/t1/$module.py" --help
            fi
            export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
            if [[ "$module" != distill_play && ! ( "$module" == distill_plan && " $* " == *" --prepare-only "* ) ]]; then
                python3 -I "$root/tools/t1_lab31.py" probe
            elif [[ ! -x "$root/.venv-t1-lab31/bin/python" ]]; then
                echo "Run ./t1.sh lab install first" >&2; exit 2
            fi
            export PYTHONPATH="$root" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
            if (( smoke )); then set -- "$@" --smoke; fi
            if [[ "$module" == distill ]]; then set -- "$@" --device cuda:0; fi
            exec "$root/.venv-t1-lab31/bin/python" -m "forget_me_not.t1.$module" "$@" ;;
        toys-velocity) course=(--challenge toys --direct-velocity) ;;
        stairs-velocity) course=(--challenge bridge --direct-velocity) ;;
        toys|bridge) course=(--challenge "$task" --waypoint) ;;
        stones) course=() ;;
        *)
            echo "Usage: $0 lab {doctor|install [--experimental-580]|probe|bench|smoke [bridge|toys|toys-distill]|toys-distill|toys-distill-play|toys-distill-scale|toys-distill-plan|stairs-velocity|toys-velocity|bridge|toys|stones} [options]"
            echo "Direct joint student and teacher comparison: see TOY_DISTILL.md"
            case "$task" in help|-h|--help) exit 0 ;; *) exit 2 ;; esac ;;
    esac
    export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
    export T1_PYTHON="$root/.venv-t1-lab31/bin/python"
    python3 -I "$root/tools/t1_lab31.py" probe
    if (( smoke )); then
        out="$(mktemp -d "${TMPDIR:-/tmp}/t1-lab31-smoke.XXXXXXXX")"
        echo "T1 Lab smoke | $task | $out" >&2
        preset=(--fresh --no-tensorboard --num-envs 4 --steps 16
                --epochs 1 --minibatches 1 --batch-envs 4 --lab-tof enhanced)
        # Keep a copied training command from extending the test or reusing a run.
        set -- "$@" --iterations 2 --out "$out"
    else
        out="runs/t1_lab31_$task"
        preset=(--num-envs 1024 --steps 64 --epochs 3 --minibatches 8 --batch-envs 32)
        set -- --out "$out" "$@"
    fi
    command=server
    set -- --stable --profile paper --dr-preset deploy --vision-dr v25 --replay packed \
        "${course[@]}" "${preset[@]}" "$@" --engine isaaclab --device cuda
fi
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
if [[ "$command" == install && $# == 1 && "$1" == mjx ]]; then
    exec bash "$root/scripts/t1_mjx_install.sh"
fi
if [[ "$command" == install ]]; then exec bash "$root/scripts/t1_install.sh" "$@"; fi
if [[ -z "${T1_PYTHON:-}" ]]; then
    for python_path in "$root/.venv-t1-mjx/bin/python" "$root/.venv-t1/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python" \
        "$root/.venv/bin/python" "$HOME/mjlab_ws/t1_foothold/.venv/bin/python"; do
        if [[ -x "$python_path" ]]; then T1_PYTHON="$python_path"; break; fi
    done
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${T1_BLAS_THREADS:-1}"
py="${T1_PYTHON:-python3}"
case "$command" in
    stable)
        exec "$root/t1.sh" server --stable --fresh --engine mjx-warp --profile paper \
            --num-envs 1024 --steps 64 --batch-envs 32 --minibatches 8 --epochs 3 \
            --replay packed --lr 3e-5 --target-kl 0.015 --window 2048 \
            --out runs/t1_stable_1024 "$@" ;;
    stairs)
        echo "Standalone stairs training has been retired. Transfer with ./t1.sh bridge --init-from <old-checkpoint> --out <new-directory>" >&2
        exit 2 ;;
    train|server|bridge|stairs-velocity|toys|toys-velocity)
        # Spawned CPU physics workers must not re-import the torch training module.
        run=("$py" -c 'from forget_me_not.t1.runner import main; main()' "$command" "$@")
        if (( smoke )); then
            "${run[@]}"
            exec python3 -I "$root/tools/t1_lab31.py" check-smoke "$task" "$out"
        fi
        exec "${run[@]}" ;;
    eval) exec "$py" -m forget_me_not.t1.evaluate "$@" ;;
    doctor) exec "$py" -m forget_me_not.t1.doctor "$@" ;;
    test) exec "$py" -m unittest discover -s "$root/forget_me_not/t1" -t "$root" -v "$@" ;;
    monitor) exec "$py" -m forget_me_not.t1.monitor "$@" ;;
    board) exec "$py" -m tensorboard.main --logdir runs "$@" ;;
    *) echo "Usage: $0 {lab|install mjx|install cu128|install cpu|doctor|test|stable|bridge|stairs-velocity|toys|toys-velocity|server|train|eval|monitor|board} [options]. See T1.md." >&2; exit 2 ;;
esac
