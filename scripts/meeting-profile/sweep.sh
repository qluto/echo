#!/bin/zsh
# Segmentation sweep at speed=0 (stream-time latency), as it was before the changes (OPTS="" for today's code). usage: sweep.sh <data_root> <out_dir> <engine> <set>... -- <min/max/pause>...
root=$1; out=$2; eng=$3; shift 3
bin=${0:a:h}/../../src-tauri/target/release/meeting-profile
sets=(); while [[ $1 != -- ]]; do sets+=$1; shift; done; shift
opts=${OPTS-adapt=0 hold=1 long=99 recent=0}; mkdir -p $out
for c in $@; do for s in $sets; do
  IFS=/ read min max pause <<< $c
  $bin replay $root/$s engine=$eng speed=0 min=$min max=$max pause=$pause ${=opts} out=$out/$eng-$s-$min-$max-$pause.jsonl 2>/dev/null || echo "FAILED $eng $s $c"
done; done
