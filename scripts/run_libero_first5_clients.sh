#!/usr/bin/env bash
set -euo pipefail

OPENPI_ROOT="/cpfs01/zsy_workspace/hyz_workspace/openpi"
LIBERO_ROOT="$OPENPI_ROOT/third_party/libero"
LIBERO_CONFIG_DIR="$OPENPI_ROOT/scripts/libero_original_config"
PYTHON_BIN="/data/disk3/zsy_workspace/intentwm_envs/intentwm_py311/bin/python"
INTENTWM_SITE_PACKAGES="/data/disk3/zsy_workspace/intentwm_envs/intentwm_py311/lib/python3.11/site-packages"
YRC_SITE_PACKAGES="/cpfs01/zsy_workspace/yrc_workspace/RoboTwin/RoboTwin/policy/pi05/.venv/lib/python3.11/site-packages"
RUN_ROOT="${1:-$OPENPI_ROOT/data/libero/first5_$(date +%Y%m%d_%H%M%S)}"

GPUS=(6 7)
PORTS=(8006 8007)
SUITES=(libero_goal libero_10)
PIDS=()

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
if [[ ! -d "$YRC_SITE_PACKAGES/bddl" ]]; then
  echo "bddl package not found in reusable YRC site-packages: $YRC_SITE_PACKAGES" >&2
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
export PYTHONPATH="$LIBERO_ROOT:$OPENPI_ROOT/packages/openpi-client/src:$INTENTWM_SITE_PACKAGES:$YRC_SITE_PACKAGES"
export LIBERO_CONFIG_PATH="$LIBERO_CONFIG_DIR"
# NVIDIA EGL readback aborts in this host's mixed robosuite stack after a
# moving rollout. OSMesa keeps rendering on CPU while policy inference stays
# on the assigned GPU; disabling Numba avoids its separate offscreen JIT crash.
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export NUMBA_DISABLE_JIT=1
# LIBERO's repository-owned init states predate PyTorch 2.6 and contain NumPy
# pickle data. The shared Torch 2.7 runtime otherwise defaults to weights_only.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

for index in "${!GPUS[@]}"; do
  gpu="${GPUS[$index]}"
  port="${PORTS[$index]}"
  suite="${SUITES[$index]}"
  suite_dir="$RUN_ROOT/$suite"
  log_file="$RUN_ROOT/$suite.log"
  mkdir -p "$suite_dir/videos"

  echo "Starting $suite: policy GPU $gpu, OSMesa rendering, port $port, task IDs 0-4, one rollout each"
  env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    "$PYTHON_BIN" examples/libero/main.py \
      --args.host 127.0.0.1 \
      --args.port "$port" \
      --args.task-suite-name "$suite" \
      --args.task-start-id 0 \
      --args.task-count 5 \
      --args.num-trials-per-task 1 \
      --args.save-first-task-video-only \
      --args.video-out-path "$suite_dir/videos" \
      >"$log_file" 2>&1 &
  PIDS+=("$!")
done

echo "Goal and LIBERO-10 evaluations are running. Logs and videos: $RUN_ROOT"
status=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || status=1
done

echo "Evaluation processes finished. Final summaries:"
for suite in "${SUITES[@]}"; do
  echo "[$suite]"
  grep -E "Total success rate:|Total episodes:" "$RUN_ROOT/$suite.log" | tail -n 2 || true
done
exit "$status"
