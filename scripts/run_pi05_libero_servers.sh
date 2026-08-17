#!/usr/bin/env bash
set -euo pipefail

OPENPI_ROOT="/cpfs01/zsy_workspace/hyz_workspace/openpi"
PYTHON_BIN="/data/disk3/zsy_workspace/intentwm_envs/intentwm_py311/bin/python"
OPENPI_CACHE="/cpfs01/luck_workspace/cache/openpi"
CHECKPOINT_DIR="/cpfs01/luck_workspace/cache/openpi/openpi-assets/checkpoints/pi05_libero"
LOG_ROOT="$OPENPI_ROOT/data/libero/server_logs/$(date +%Y%m%d_%H%M%S)"

GPUS=(6 7)
PORTS=(8006 8007)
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
if [[ ! -d "$CHECKPOINT_DIR/params" ]]; then
  echo "pi05_libero checkpoint not found: $CHECKPOINT_DIR" >&2
  exit 1
fi
if [[ ! -f "$OPENPI_CACHE/big_vision/paligemma_tokenizer.model" ]]; then
  echo "Paligemma tokenizer not found in cache: $OPENPI_CACHE/big_vision/paligemma_tokenizer.model" >&2
  exit 1
fi

for port in "${PORTS[@]}"; do
  if is_port_listening "$port"; then
    echo "Port $port is already in use. Stop the old server before launching this four-GPU run." >&2
    exit 1
  fi
done

mkdir -p "$LOG_ROOT"
cd "$OPENPI_ROOT"

export PYTHONNOUSERSITE=1
export OPENPI_DATA_HOME="$OPENPI_CACHE"
export PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

for index in "${!GPUS[@]}"; do
  gpu="${GPUS[$index]}"
  port="${PORTS[$index]}"
  log_file="$LOG_ROOT/gpu${gpu}_port${port}.log"

  echo "Starting pi05_libero server: physical GPU $gpu, port $port"
  env CUDA_VISIBLE_DEVICES="$gpu" \
    "$PYTHON_BIN" scripts/serve_policy.py \
      --port "$port" \
      policy:checkpoint \
      --policy.config pi05_libero \
      --policy.dir "$CHECKPOINT_DIR" \
      >"$log_file" 2>&1 &
  PIDS+=("$!")
done

echo "Loading two local checkpoint instances. Logs: $LOG_ROOT"
all_ready=false
for _ in $(seq 1 900); do
  all_ready=true
  for index in "${!PIDS[@]}"; do
    if ! kill -0 "${PIDS[$index]}" 2>/dev/null; then
      echo "Server for GPU ${GPUS[$index]} exited during startup." >&2
      tail -n 40 "$LOG_ROOT/gpu${GPUS[$index]}_port${PORTS[$index]}.log" >&2 || true
      exit 1
    fi
    if ! is_port_listening "${PORTS[$index]}"; then
      all_ready=false
    fi
  done
  if [[ "$all_ready" == true ]]; then
    break
  fi
  sleep 1
done

if [[ "$all_ready" != true ]]; then
  echo "Timed out waiting for ports 8006-8007 after 15 minutes." >&2
  exit 1
fi

echo "Both policy servers are ready on ports 8006-8007. Keep this terminal open."
echo "Run ./scripts/run_libero_4x10_clients.sh in the second terminal."

status=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
