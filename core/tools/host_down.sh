#!/bin/bash
# Stop the host started by host_up.sh: SIGTERM to its process group, SIGKILL after 30 s.
#   host_down.sh RUNDIR
set -u
RUN=$1
PID=$(cat "$RUN/vllm.pid" 2>/dev/null)
if [ -z "$PID" ]; then
    echo "no pid file in $RUN"
    exit 1
fi
if ! kill -0 "$PID" 2>/dev/null; then
    echo "not running"
    exit 0
fi
# the pid is a process group leader (setsid); make sure it is still our vllm before signalling the group
if ! tr '\0' ' ' < "/proc/$PID/cmdline" | grep -q -E "vllm|sglang"; then
    echo "pid $PID is not an engine process (vllm, sglang) any more; not signalling"
    exit 1
fi
kill -TERM -- "-$PID"
for i in $(seq 1 30); do
    if ! pgrep -g "$PID" > /dev/null; then
        echo "stopped after $i s"
        exit 0
    fi
    sleep 1
done
kill -KILL -- "-$PID"
sleep 1
echo "killed"
