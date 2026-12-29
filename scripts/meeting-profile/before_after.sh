#!/bin/zsh
# Before/after replays at speed=0, in one process so that identical chunks are transcribed once
# (latency is stream time; don't read ASR time or power off these).
# usage: before_after.sh <out_dir> <engine> <set dir>...      every set without echo, then with it at several levels
bin=${BIN:-${0:a:h}/../../src-tauri/target/release/meeting-profile}; out=$1; eng=$2; shift 2; mkdir -p $out
before="adapt=0 hold=1 long=99 recent=0"
for d in $@; do s=${d:t}
  for e in none "-6 350" "-12 60" "-20 350" "-30 60"; do  # level dB, delay ms
    [[ $e == none ]] && { name=; o=; } || { name=echo${${e% *}#-}-; o="echo=${e% *} echo_ms=${e#* }"; }
    print -r -- "$d engine=$eng speed=0 out=$out/$eng-$name""before-$s.jsonl $o $before"
    print -r -- "$d engine=$eng speed=0 out=$out/$eng-$name""after-$s.jsonl $o"
  done
done | $bin many 2>$out/$eng.log || tail -3 $out/$eng.log
