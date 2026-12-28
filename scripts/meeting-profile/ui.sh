#!/bin/zsh
# usage: ui.sh <bin_dir with uihost+sampler> <dist> <out_dir> <lines> <phase> <seconds> [poll_ms] [line every s]
b=$1; out=$3/ui-$4-$5-${7:-0}-${8:-0}-${2:t}
$b/uihost $2 $4 $5 $6 ${7:-0} ${8:-0} > $out.log 2>/dev/null & h=$!
until grep -q ^pids $out.log 2>/dev/null; do sleep 0.2; done
$b/sampler 1000 $(($6 - 1.5)) ${=$(grep ^pids $out.log | cut -d' ' -f2-)} > $out.csv
wait $h; echo "${out:t} $(grep ^dom $out.log)"
