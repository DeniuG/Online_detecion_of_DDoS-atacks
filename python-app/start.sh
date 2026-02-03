#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./start.sh           -> запустить оба сервиса и мониторить их
#   ./start.sh shell     -> запустить оба сервиса в фоне и открыть интерактивный python;
#                          после выхода python сервисы будут остановлены

ALERTS_PORT=${ALERTS_PORT:-8000}
PROC_PORT=${PROC_PORT:-8001}
HOST=${HOST:-0.0.0.0}

ALERTS_MODULE=${ALERTS_MODULE:-"alerts_api:app"}
PROC_MODULE=${PROC_MODULE:-"online_processor:app"}
APP_DIR=${APP_DIR:-"/app"}

LOG_DIR=${LOG_DIR:-"/app/logs"}
mkdir -p "$LOG_DIR"

start_uvicorn() {
  local module=$1
  local port=$2
  local logfile=$3

  # Запускаем uvicorn в фоне и логируем вывод
  (
    # сохраняем окружение и рабочую директорию
    cd "$APP_DIR" || exit 1
    exec uvicorn "$module" --host "$HOST" --port "$port" --app-dir "$APP_DIR" --log-level info
  ) >>"$logfile" 2>&1 &

  local pid=$!
  echo "$pid"
}

wait_for_pid_alive() {
  local pid=$1
  local logfile=$2
  # даём небольшой таймаут, чтобы процесс успел выкинуть ошибку при старте
  sleep 1
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "Process $pid exited immediately; dumping log ($logfile):"
    echo "----------------- START LOG -----------------"
    sed -n '1,200p' "$logfile" || true
    echo "------------------ END LOG ------------------"
    return 1
  fi
  return 0
}

if [ "${1:-}" = "shell" ]; then
  echo "Starting services in background (shell mode)..."
  ALERTS_LOG="$LOG_DIR/alerts.log"
  PROC_LOG="$LOG_DIR/online_processor.log"

  PID_ALERTS=$(start_uvicorn "$ALERTS_MODULE" "$ALERTS_PORT" "$ALERTS_LOG")
  if ! wait_for_pid_alive "$PID_ALERTS" "$ALERTS_LOG"; then
    echo "Alerts failed to start. See $ALERTS_LOG"
    exit 1
  fi

  PID_PROC=$(start_uvicorn "$PROC_MODULE" "$PROC_PORT" "$PROC_LOG")
  if ! wait_for_pid_alive "$PID_PROC" "$PROC_LOG"; then
    echo "Processor failed to start. See $PROC_LOG"
    kill -TERM "$PID_ALERTS" 2>/dev/null || true
    wait "$PID_ALERTS" 2>/dev/null || true
    exit 1
  fi

  echo "alerts PID=$PID_ALERTS, processor PID=$PID_PROC"
  echo "Opening interactive Python. Exit (Ctrl-D or exit()) to stop services."
  python -i

  echo "Interactive Python exited — stopping services..."
  kill -TERM "$PID_ALERTS" "$PID_PROC" 2>/dev/null || true
  wait "$PID_ALERTS" 2>/dev/null || true
  wait "$PID_PROC" 2>/dev/null || true
  exit 0
fi

# Обычный режим: запускаем оба сервиса и мониторим их состояние
echo "Starting alerts on $HOST:$ALERTS_PORT ($ALERTS_MODULE)"
ALERTS_LOG="$LOG_DIR/alerts.log"
PID_ALERTS=$(start_uvicorn "$ALERTS_MODULE" "$ALERTS_PORT" "$ALERTS_LOG")
if ! wait_for_pid_alive "$PID_ALERTS" "$ALERTS_LOG"; then
  echo "Alerts failed to start. See $ALERTS_LOG"
  exit 1
fi

echo "Starting processor on $HOST:$PROC_PORT ($PROC_MODULE)"
PROC_LOG="$LOG_DIR/online_processor.log"
PID_PROC=$(start_uvicorn "$PROC_MODULE" "$PROC_PORT" "$PROC_LOG")
if ! wait_for_pid_alive "$PID_PROC" "$PROC_LOG"; then
  echo "Processor failed to start. See $PROC_LOG"
  # останавливаем alerts и выходим
  kill -TERM "$PID_ALERTS" 2>/dev/null || true
  wait "$PID_ALERTS" 2>/dev/null || true
  exit 1
fi

echo "Started: alerts PID=$PID_ALERTS, processor PID=$PID_PROC"
echo "Logs: $ALERTS_LOG, $PROC_LOG"

_cleanup() {
  echo "Termination signal received, stopping children..."
  kill -TERM "$PID_ALERTS" "$PID_PROC" 2>/dev/null || true
  wait "$PID_ALERTS" 2>/dev/null || true
  wait "$PID_PROC" 2>/dev/null || true
  exit 0
}
trap _cleanup SIGTERM SIGINT

# Мониторим процессы: если один упал — останавливаем второй и выходим
while true; do
  if ! kill -0 "$PID_ALERTS" 2>/dev/null; then
    echo "alerts process $PID_ALERTS not running, shutting down processor $PID_PROC"
    cat "$ALERTS_LOG" || true
    kill -TERM "$PID_PROC" 2>/dev/null || true
    wait "$PID_PROC" 2>/dev/null || true
    exit 1
  fi
  if ! kill -0 "$PID_PROC" 2>/dev/null; then
    echo "processor process $PID_PROC not running, shutting down alerts $PID_ALERTS"
    cat "$PROC_LOG" || true
    kill -TERM "$PID_ALERTS" 2>/dev/null || true
    wait "$PID_ALERTS" 2>/dev/null || true
    exit 1
  fi
  sleep 1
done
