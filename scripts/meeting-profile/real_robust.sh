#!/bin/zsh
# Real speech under noise and speaker echo (see real_robust.py). usage: [BIN=…] [ENGINES="haas parakeet"] real_robust.sh <recording.wav>...
bin=${BIN:-${0:a:h}/../../src-tauri/target/release/meeting-profile}; cd ${0:a:h}
secs=${SECONDS_EACH:-240}; before="adapt=0 hold=1 long=99 recent=0"; whole="adapt=0 hold=0 long=99 recent=0 min=8 max=28"
links=$(mktemp -d); i=0; for f in $@; do i=$((i+1)); ln -s ${f:a} $links/$i.wav; done  # paths without spaces
trap 'for l in $links/*.wav; do unlink $l; done; rmdir $links' EXIT
for e in ${=ENGINES:-haas parakeet}; do for i in {1..$#}; do f=$links/$i.wav
  j() { print -r -- "/ mic=$f speed=0 seconds=$secs engine=$e rec=$i $@" }
  for x in clean snr20 snr10; do
    n=; [[ $x == snr* ]] && n=snr=${x#snr}
    j solo=1 case=$x conf=ref $whole
    j solo=1 case=$x conf=before $n $before
    j solo=1 case=$x conf=now $n
  done
  for x in echo12 echo12n; do  # n: with noise too
    n=; [[ $x == *n ]] && n=snr=15
    y="solo=1 alternate=1 case=$x"
    j $y conf=ref $whole
    j $y conf=before echo=-12 echo_ms=150 $n $before
    j $y conf=now echo=-12 echo_ms=150 $n
  done
done; done | $bin many 2>/dev/null | uv run --no-project --with rapidfuzz --with pykakasi --with numpy python real_robust.py
