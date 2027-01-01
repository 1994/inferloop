#!/bin/bash
# usage: matrix.sh TAG PROTOCOL URL, from the repository root with prepared clips in ./clips
tag=$1; out=runs/$tag; mkdir -p $out
go() { name=$1; shift; echo "== $name $(date +%T)"; python3 tools/bench/omni-duplex.py run --protocol $P --url $U --clips clips --output-dir $out/$name "$@" > $out/$name.txt 2>&1; echo "exit $?"; }
P=$2; U=$3
go warm1 --turns 2
go warm4 --sessions 4 --turns 1
go turns-1 --sessions 1 --turns 3 --conversations 7
go turns-2 --sessions 2 --turns 3 --conversations 5
go turns-4 --sessions 4 --turns 3 --conversations 4
go turns-8 --sessions 8 --turns 3 --conversations 3
go sync-4 --sessions 4 --turns 1 --conversations 6 --same-clip
go noise-1 --sessions 1 --turns 3 --conversations 3 --noise 0.003
go noise-4 --sessions 4 --turns 3 --conversations 2 --noise 0.003
go barge-1 --scenario barge-in --sessions 1 --turns 1 --conversations 16 --max-tokens 128
go barge-2 --scenario barge-in --sessions 2 --turns 1 --conversations 10 --max-tokens 128
go barge-4 --scenario barge-in --sessions 4 --turns 1 --conversations 6 --max-tokens 128
go barge-8 --scenario barge-in --sessions 8 --turns 1 --conversations 4 --max-tokens 128
go idle-4 --scenario idle --sessions 4 --idle-seconds 30 --noise 0.003
echo MATRIX_DONE
