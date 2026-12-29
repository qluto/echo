#!/bin/zsh
# Prototype settings at speed=0. usage: sweep_proto.sh <data_root> <out_dir>
bin=${0:a:h}/../../src-tauri/target/release/meeting-profile; mkdir -p $2
run() { local tag=$1 set=$2; shift 2; $bin replay $root/$set speed=0 out=$out/$tag-$set.jsonl $@ 2>/dev/null || echo "FAILED $tag $set"; }
root=$1; out=$2
for s in meeting snr20 snr15 snr10; do
  run a40-4-15-05 $s adapt=1 hold=1 long=99 recent=0
  run a40-4-15-03 $s adapt=1 hold=1 long=99 recent=0 pause=0.3
  run a40-3-10-03 $s adapt=1 hold=1 long=99 recent=0 pause=0.3 min=3 max=10
  run a40-2-8-03 $s adapt=1 hold=1 long=99 recent=0 pause=0.3 min=2 max=8
  run nohold-4-15-05 $s adapt=0 hold=0
  run nohold-a40-3-10-03 $s adapt=1 hold=0 pause=0.3 min=3 max=10
done
# The other side coming out of the speakers into the mic (-12 dB): what the echo check is for.
for s in meeting snr20; do
  run echo-4-15-05 $s mic=me_echo.wav adapt=0 hold=1 long=99 recent=0
  run echo-nohold-4-15-05 $s mic=me_echo.wav adapt=0 hold=0
  run echo-a40-3-10-03 $s mic=me_echo.wav adapt=1 hold=1 long=99 recent=0 pause=0.3 min=3 max=10
done
