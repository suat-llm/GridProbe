#!/bin/bash
# wait until lane log $1 says finished, then run one more lane: vsp_after.sh LANELOG GPUS SPEC...
L=$1; shift; until grep -q "lane .* finished" $L; do sleep 60; done
exec bash /path/to/gridprobe-workdir/vsp-v11/adapter/vsp_lane.sh "$@"
