#!/bin/bash
set -e

# Always run from the project root (where this script lives)
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-5000}"

# Stop both services when this script is stopped
trap 'kill $FASTAPI_PID $FLASK_PID 2>/dev/null' EXIT INT TERM

echo "Starting FastAPI backend on port $API_PORT..."
"$PYTHON" -m uvicorn api.main:app --host 0.0.0.0 --port "$API_PORT" &
FASTAPI_PID=$!

echo "Waiting for FastAPI to be ready..."
for i in $(seq 1 30); do
    if "$PYTHON" -c "import urllib.request; urllib.request.urlopen('http://localhost:$API_PORT/')" 2>/dev/null; then
        echo "FastAPI is ready."
        break
    fi
    sleep 1
done

echo "Starting Flask frontend on port $WEB_PORT..."
FASTAPI_URL="http://localhost:$API_PORT" WEB_PORT="$WEB_PORT" "$PYTHON" frontend/app.py &
FLASK_PID=$!

echo ""
echo "Both services running:"
echo "  Web UI  → http://localhost:$WEB_PORT"
echo "  API     → http://localhost:$API_PORT"
echo "  API docs→ http://localhost:$API_PORT/docs"
echo ""

# Wait for either process to exit
wait $FASTAPI_PID $FLASK_PID
