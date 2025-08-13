#!/usr/bin/env bash
set -euo pipefail
COMPOSE="docker compose --env-file ./.env"

case "${1:-}" in
  start)   $COMPOSE up -d ;;
  stop)    $COMPOSE down ;;
  restart) $COMPOSE down; $COMPOSE up -d ;;
  build)   $COMPOSE build --no-cache; $COMPOSE up -d ;;
  logs)    $COMPOSE logs -f ${2:-} ;;
  status)  $COMPOSE ps ;;
  exec)    shift; $COMPOSE exec "$@" ;;
  pull)    $COMPOSE pull ;;
  prune)   docker system prune -af --volumes ;;
  *) echo "Usage: $0 {start|stop|restart|build|logs [svc]|status|exec <svc> [cmd]|pull|prune}"; exit 1 ;;
esac

