#!/bin/sh
# Starts the audio decision gateway on port 8765 with the box's Langfuse keys. Safe to re-run.
cd "$(dirname "$0")"
set -a; . ./.env; . "$HOME/formantai/.env.langfuse"; set +a
WS_HOST=0.0.0.0 WS_PORT=8765 nohup .venv/bin/python gateway.py >> gateway.log 2>&1 < /dev/null &
