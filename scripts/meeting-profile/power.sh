#!/bin/zsh
# Replay with the sampler attached. usage: power.sh <bin_dir with sampler> <data_dir> <out_prefix> [replay options…]
bin=${0:a:h}/../../src-tauri/target/release/meeting-profile
$bin replay $2 out=$3.jsonl ${@:4} 2>/dev/null & p=$!
$1/sampler 100 100000 $p > $3.csv
wait $p
