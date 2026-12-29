#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
if [ -f .local/web.pid ];then
 pid=$(cat .local/web.pid)
 if ps -p "$pid" -o command= | grep -q 'uvicorn backend.main:app' && lsof -a -p "$pid" -d cwd -Fn | grep -Fxq "n$PWD";then
    kill -TERM "$pid"
    for i in {1..40};do kill -0 "$pid" 2>/dev/null || break; sleep .25;done
 fi
fi
bash scripts/serve.sh
