#!/bin/bash
# submit_v2.sh <job.py> [timeout_s] [tail_bytes] : copie le job dans la file, attend la fin, affiche la fin du journal
# (dérivé de formic_inkling/lab/submit_ink.sh)
job=$1; to=${2:-600}; name=$(basename $job .py)
rm -f /workspace/work_v2/logs/$name.done
cp $job /workspace/work_v2/queue/$name.py
for i in $(seq 1 $to); do [ -f /workspace/work_v2/logs/$name.done ] && break; sleep 1; done
tail -c ${3:-6000} /workspace/work_v2/logs/$name.log
