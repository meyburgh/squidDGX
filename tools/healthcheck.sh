#!/bin/sh
# Container health check: asks the running `squidDGX serve` on the ports it was started with.
# Usage: healthcheck.sh [binary]; healthy (exit 0) while the process is not a server.
bin=${1:-/src/build/squidDGX}
proc=${PROC_DIR:-/proc}
cmdline=
for p in "$proc"/[0-9]*; do
    if [ "$(readlink "$p/exe" 2>/dev/null)" = "$bin" ]; then cmdline=$p/cmdline; break; fi
done
[ -n "$cmdline" ] || exit 1

serve=0 host=127.0.0.1 port=8000 semif=8897 prev=
while IFS= read -r arg; do
    case $prev in
        --port) port=$arg ;;
        --semif-port) semif=$arg ;;
        --host) host=$arg ;;
    esac
    [ "$arg" = serve ] && [ "$prev" = "$bin_arg" ] && serve=1
    [ -z "$prev" ] && bin_arg=$arg
    prev=$arg
done <<EOF
$(tr '\0' '\n' <"$cmdline")
EOF
[ "$serve" = 1 ] || exit 0
[ "$host" = 0.0.0.0 ] && host=127.0.0.1

curl -fsS -m 4 -o /dev/null "http://$host:$port/health" || exit 1
# Port 0 turns the decision endpoint off; on the main port it is not separate.
if [ "$semif" != 0 ] && [ "$semif" != "$port" ]; then
    curl -fsS -m 4 -o /dev/null "http://$host:$semif/health" || exit 1
fi
