#!/bin/bash
# Daemon-side test of kvlend without an engine and without GPU work: the daemon (with --kv-lend), the fake adapter,
# fake guests. Needs one managed card that is idle (the daemon only queries it).
#   t_kvlend_daemon.sh CARD          MEM_MIB: what the commands of A, B, C and F need; more than the card has free and
#                                    less than that plus 60000 (default 120000, for a 96 GB card; 185000 on an H200)
set -u
C="$(cd "$(dirname "$0")/../.." && pwd)"; K="$C/kvlend/tools"; CARD=$1
PY=${PY:?set PY to a Python that has vLLM}
M=${MEM_MIB:-120000}
R=/dev/shm/kvlend-dtest-$$; rm -rf $R; mkdir -p $R
export PAOD_SOCK=$R/run/sock PAOD_DIR=$R/gate
$PY "$C/paodd.py" --gpu $CARD --service 18377:18378:interactive:$CARD --kv-lend 18378 --run-dir $R/run --python $PY \
    --lend-cooldown-s 2 --lend-wait-s 20 > $R/daemon.log 2>&1 &
DP=$!
for i in $(seq 1 100); do [ -S $R/run/sock ] && break; sleep 0.1; done
$PY "$K/fake_adapter.py" $R/run/kvlend-18378 60000 200 &
FP=$!
sleep 1
RUN="$PY $C/paod-run"
echo "== A: lent, reclaimed after 3 s, started again, finishes"
( $RUN --gpu $CARD --mem $M --may-borrow --timeout 60 -- $PY "$K/fake_guest.py" 6 $R/doneA > $R/A.out 2> $R/A.err; echo "exit $?" >> $R/A.err ) &
AP=$!
sleep 3; touch $R/run/kvlend-18378/trigger_reclaim
wait $AP; cat $R/A.out; cat $R/A.err; cat $R/doneA 2>/dev/null
echo "== B: reclaimed, no restart allowed"
( $RUN --gpu $CARD --mem $M --may-borrow --max-restarts 0 --timeout 60 -- $PY "$K/fake_guest.py" 6 $R/doneB > $R/B.out 2> $R/B.err; echo "exit $?" >> $R/B.err ) &
BP=$!
sleep 3; touch $R/run/kvlend-18378/trigger_reclaim
wait $BP; cat $R/B.err; [ -f $R/doneB ] && echo "B: done file exists (wrong)" || echo "B: no done file (right)"
echo "== C: needs lent memory but its time limit is too long"
$RUN --gpu $CARD --mem $M --may-borrow --timeout 1000 -- $PY "$K/fake_guest.py" 1 $R/doneC; echo "exit $?"
echo "== D: fits into free memory, nothing lent"
$RUN --gpu $CARD --mem 1000 --may-borrow --timeout 60 -- $PY "$K/fake_guest.py" 1 $R/doneD; echo "exit $?"
echo "== E: needs more than can be lent: waits, then refused"
$RUN --gpu $CARD --mem 300000 --may-borrow --timeout 60 -- $PY "$K/fake_guest.py" 1 $R/doneE; echo "exit $?"
echo "== F: no --may-borrow: started as before (no lending)"
$RUN --gpu $CARD --mem $M --timeout 60 -- $PY "$K/fake_guest.py" 1 $R/doneF; echo "exit $?"
echo "== fake adapter log"; cat $R/run/kvlend-18378/fake.log
echo "== daemon log (lending lines)"; grep -i "takes its memory\|lending\|kvlend" $R/daemon.log | cut -c1-260
echo "== job log"; grep -c . $R/run/jobs.jsonl; grep '"reclaim"' $R/run/jobs.jsonl | cut -c1-260
kill $FP; kill -TERM $DP; wait $DP 2>/dev/null
rm -rf $R
