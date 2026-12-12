#!/bin/bash
# HYBP1PC (chat 14 12-11): P1t tissue law on real text V256 NTR100k S16 (K800 KW20 = Aster P1 setting), return per contact PC {1,2,4} vs POOL96 ref; COIN2.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
while pgrep -f p1fan[.]sh >/dev/null; do sleep 30; done
for X in "POOLPC=1" "POOLPC=2" "POOLPC=4" "POOL=96"; do
  T=$(echo $X | tr -d '='); echo "== $X"; env $X K=800 KW=20 V=256 NTR=100000 S=16 ARMS=tissue TAG=pc_$T $P -u p1f_run.py
done
