#!/bin/zsh
# Meetings the changes were not designed on: other script, voices, seeds, kinds of noise, and echo with room reverb
# (me_echo.wav). h-* showed a flaw in the first design (faint echo in a noisy room); f-* were made after the fix.
# usage: held_out.sh <out_root>
cd ${0:a:h}; out=$1; J="(Japanese (Japan))"
gen() { uv run --no-project --with numpy python make_meeting.py $out/$@ & (( ++n % 4 )) || wait }  # `say` hangs when a dozen run at once
A=(script=2 "me=Sandy $J" "others=Rocko $J"); B=(script=2 "me=Eddy $J" "others=Flo $J")
gen h-quiet $A seed=21 echo=-10 echo_ms=90 echo_rt=0.4
gen h-pink10 10 $A seed=22 echo=-12 echo_ms=90 echo_rt=0.4
gen h-swell12 12 $A seed=23 noise=swell echo=-16 echo_ms=250 echo_rt=0.4
gen h-fan15 15 $B seed=24 noise=fan rt=0.8 echo=-20 echo_ms=180 echo_rt=0.6
gen h-swell20 20 $B seed=25 noise=swell echo=-20 echo_ms=350 echo_rt=0.4
gen h-pink10b 10 $B seed=26 rt=0.8 echo=-8 echo_ms=120 echo_rt=0.6
C=(script=2 "me=Shelley $J" others=Kyoko); D=("me=Grandpa $J" "others=Shelley $J")
gen f-quiet $C seed=31 echo=-18 echo_ms=200 echo_rt=0.4
gen f-swell10 10 $C seed=32 noise=swell echo=-14 echo_ms=300 echo_rt=0.6
gen f-fan12 12 $C seed=33 noise=fan echo=-10 echo_ms=60 echo_rt=0.4
gen f-pink15 15 $C seed=34 echo=-22 echo_ms=250 echo_rt=0.4
gen f-swell15 15 $D seed=35 noise=swell echo=-16 echo_ms=150 echo_rt=0.4
gen f-pink12 12 $D seed=36 rt=0.8 echo=-12 echo_ms=90 echo_rt=0.8
wait
