#!/bin/zsh
# Before/after on real recordings. Transcripts go through pipes only: never on disk, never printed.
# usage: real_before_after.sh <recording.wav>...
bin=${0:a:h}/../../src-tauri/target/release/meeting-profile
cd ${0:a:h}
for f in $@; do
  r() { $bin replay / mic=$f solo=1 seconds=900 speed=0 $@ 2>/dev/null }
  uv run --no-project --with rapidfuzz --with pykakasi --with numpy python real.py \
    <(r min=8 max=28 adapt=0 hold=1 long=99 recent=0) <(r adapt=0 hold=1 long=99 recent=0) <(r) | tail -3 | cut -d'|' -f2-
done
