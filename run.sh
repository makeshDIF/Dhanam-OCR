#!/usr/bin/env bash
# Dhanam OCR launcher — FastAPI + static UI on http://127.0.0.1:8005 (CPU-only).
#   ./run.sh           start the server (bootstraps .venv on first run)
#   ./run.sh --setup   (re)install pinned dependencies into .venv
#   ./run.sh --test    run the pytest suite
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

HOST="127.0.0.1"
PORT="${DHANAM_PORT:-8005}"
VENV="$APP_DIR/.venv"

# CPU thread discipline: one worker, 4 BLAS/ONNX threads, no oversubscription.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
# Hugging Face: runtime is offline - the TrOCR weights come from the local cache only
# (fetched once by --setup); no document data ever leaves this machine.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export CUDA_VISIBLE_DEVICES=""

pick_python() {
  for c in "${PYTHON:-}" python3.12 "$HOME/.pyenv/versions/3.12.12/bin/python" python3.11 python3; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 || continue
    if "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  echo "ERROR: need Python 3.10–3.12 (rapidocr-onnxruntime has no wheels for newer). Set PYTHON=/path/to/python3.12" >&2
  return 1
}

setup() {
  local py; py="$(pick_python)"
  echo "==> Creating virtualenv with $py"
  "$py" -m venv "$VENV"
  "$VENV/bin/pip" install --quiet --upgrade pip
  echo "==> Installing pinned CPU dependencies"
  "$VENV/bin/pip" install --quiet --no-deps -r requirements.txt
  echo "==> Fetching the TrOCR handwriting model (one-time, ~1.3 GB public weights)"
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$VENV/bin/python" -c "from huggingface_hub import snapshot_download; \
snapshot_download('microsoft/trocr-base-handwritten', allow_patterns=['*.json', '*.txt', 'model.safetensors'])"
  echo "==> Done"
}

case "${1:-}" in
  --setup) setup; exit 0 ;;
  --test)  [ -x "$VENV/bin/python" ] || setup; exec "$VENV/bin/python" -m pytest -q tests ;;
esac

[ -x "$VENV/bin/uvicorn" ] || setup

for p in 8000 8001 3000 3001 3003; do
  [ "$PORT" = "$p" ] && { echo "ERROR: port $p is reserved for other services." >&2; exit 1; }
done
if command -v ss >/dev/null 2>&1 && ss -ltn "( sport = :$PORT )" | grep -q LISTEN; then
  echo "ERROR: port $PORT is already in use." >&2; exit 1
fi

echo "==> Dhanam OCR on http://$HOST:$PORT  (OMP_NUM_THREADS=$OMP_NUM_THREADS, 1 worker)"
exec "$VENV/bin/uvicorn" backend.main:app --host "$HOST" --port "$PORT" --workers 1 \
  --no-server-header --log-level info
