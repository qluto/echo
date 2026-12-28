#!/bin/zsh
# Fixed-length chunks with the sampler attached. usage: bench.sh <bin_dir> <wav> <out_prefix> [bench options…]
bin=${0:a:h}/../../src-tauri/target/release/meeting-profile
$bin bench $2 ${@:4} > $3.jsonl 2>/dev/null & p=$!
$1/sampler 100 100000 $p > $3.csv
wait $p
