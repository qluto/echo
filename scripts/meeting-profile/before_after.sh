#!/bin/zsh
# Before/after replays at speed=0, a few at a time (latency is stream time; don't read ASR time off these).
# usage: [ONLY=<pattern>] before_after.sh <data_root> <out_dir> [engine]
bin=${0:a:h}/../../src-tauri/target/release/meeting-profile; root=$1; out=$2; eng=${3:-haas}; mkdir -p $out
before="adapt=0 hold=1"; jobs=()
add() { [[ $1-$2 == ${~ONLY:-*} ]] || return 0; jobs+=("$bin replay $root/$2 engine=$eng speed=0 out=$out/$eng-$1-$2.jsonl ${*:3} 2>/dev/null || echo FAILED $1 $2") }
for s in meeting snr20 snr15 snr10; do
  add before $s $before; add pause $s hold=1; add after $s
  add echo12-before $s echo=-12 $before; add echo12-pause $s echo=-12 hold=1; add echo12-after $s echo=-12
done
if [[ $eng == haas ]]; then for s in meeting snr20; do for e in "-6 350" "-20 350" "-30 60"; do  # level dB, delay ms
  add echo${${e% *}#-}-before $s echo=${e% *} echo_ms=${e#* } $before; add echo${${e% *}#-}-pause $s echo=${e% *} echo_ms=${e#* } hold=1; add echo${${e% *}#-}-after $s echo=${e% *} echo_ms=${e#* }
done; done; fi
printf '%s\0' $jobs | xargs -0 -n 1 -P 3 zsh -c
