#!/usr/bin/env bash
set -euo pipefail

OPENPI_ROOT="/cpfs01/zsy_workspace/hyz_workspace/openpi"
LIBERO_ROOT="$OPENPI_ROOT/third_party/libero"
LIBERO_CONFIG_DIR="$OPENPI_ROOT/scripts/libero_original_config"
PYTHON_BIN="/data/disk3/zsy_workspace/intentwm_envs/intentwm_py311/bin/python"
INTENTWM_SITE_PACKAGES="/data/disk3/zsy_workspace/intentwm_envs/intentwm_py311/lib/python3.11/site-packages"
YRC_SITE_PACKAGES="/cpfs01/zsy_workspace/yrc_workspace/RoboTwin/RoboTwin/policy/pi05/.venv/lib/python3.11/site-packages"
RUN_ROOT="${1:-$OPENPI_ROOT/data/libero/4x10_$(date +%Y%m%d_%H%M%S)}"

GPUS=(6 7)
PORTS=(8006 8007)
SUITES=(libero_spatial libero_object libero_goal libero_10)
PIDS=()
SLOT_COUNT=${#PORTS[@]}
SUITE_COUNT=${#SUITES[@]}

is_port_listening() {
  ss -ltnH | awk -v suffix=":$1" '$4 ~ suffix "$" { found=1 } END { exit(found ? 0 : 1) }'
}

cleanup() {
  if (( ${#PIDS[@]} > 0 )); then
    kill "${PIDS[@]}" 2>/dev/null || true
    wait "${PIDS[@]}" 2>/dev/null || true
  fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python interpreter not executable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$LIBERO_CONFIG_DIR/config.yaml" ]]; then
  echo "Original LIBERO config not found: $LIBERO_CONFIG_DIR/config.yaml" >&2
  exit 1
fi
if [[ ! -d "$LIBERO_ROOT/libero" ]]; then
  echo "LIBERO package not found: $LIBERO_ROOT/libero" >&2
  exit 1
fi
if [[ ! -d "$YRC_SITE_PACKAGES/bddl" ]]; then
  echo "bddl package not found in reusable YRC site-packages: $YRC_SITE_PACKAGES" >&2
  exit 1
fi
if (( SLOT_COUNT == 0 || SLOT_COUNT != ${#GPUS[@]} )); then
  echo "GPU and policy-port slot counts must match and be non-zero." >&2
  exit 1
fi

for port in "${PORTS[@]}"; do
  if ! is_port_listening "$port"; then
    echo "No policy server is listening on port $port. Start run_pi05_libero_servers.sh first." >&2
    exit 1
  fi
done

mkdir -p "$RUN_ROOT"
cd "$OPENPI_ROOT"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$LIBERO_ROOT:$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src:$INTENTWM_SITE_PACKAGES:$YRC_SITE_PACKAGES"
export LIBERO_CONFIG_PATH="$LIBERO_CONFIG_DIR"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export NUMBA_DISABLE_JIT=1
# LIBERO's repository-owned init states predate PyTorch 2.6 and contain NumPy
# pickle data. The shared Torch runtime otherwise defaults to weights_only.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

for ((batch_start = 0; batch_start < SUITE_COUNT; batch_start += SLOT_COUNT)); do
  batch_number=$((batch_start / SLOT_COUNT + 1))
  PIDS=()

  for ((slot = 0; slot < SLOT_COUNT; slot++)); do
    suite_index=$((batch_start + slot))
    if (( suite_index >= SUITE_COUNT )); then
      break
    fi

    gpu="${GPUS[$slot]}"
    port="${PORTS[$slot]}"
    suite="${SUITES[$suite_index]}"
    suite_dir="$RUN_ROOT/$suite"
    log_file="$RUN_ROOT/$suite.log"
    mkdir -p "$suite_dir"

    echo "Starting $suite (batch $batch_number): policy GPU $gpu, OSMesa rendering, port $port, task IDs 0-9, one rollout each"
    env \
      CUDA_VISIBLE_DEVICES="$gpu" \
      "$PYTHON_BIN" examples/libero/main.py \
        --args.host 127.0.0.1 \
        --args.port "$port" \
        --args.task-suite-name "$suite" \
        --args.task-start-id 0 \
        --args.task-count 10 \
        --args.num-trials-per-task 1 \
        --args.no-save-videos \
        >"$log_file" 2>&1 &
    PIDS+=("$!")
  done

  batch_status=0
  for pid in "${PIDS[@]}"; do
    wait "$pid" || batch_status=1
  done
  if (( batch_status != 0 )); then
    echo "LIBERO batch $batch_number failed; see logs under $RUN_ROOT." >&2
    exit "$batch_status"
  fi
done

echo "Four LIBERO suites finished: 10 tasks per suite, one rollout per task, no videos saved."
echo "Result logs: $RUN_ROOT"

status=0

echo "Evaluation processes finished. Final summaries:"
for suite in "${SUITES[@]}"; do
  echo "[$suite]"
  grep -E "Total success rate:|Total episodes:" "$RUN_ROOT/$suite.log" | tail -n 2 || true
done
exit "$status"
