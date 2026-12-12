#!/bin/bash
# HYBP1DEC2 (Mac 12-12): word-cell readout with graded laws: WORDRO+DELTA (cell estimates P(word|active cells)), WORDRO+BOTH (potentiate when fired-and-arrived). V256 K1600 KW40 FAN6 S16.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
for X in "WORDRO=1 DELTA=1" "WORDRO=1 BOTH=1" "WORDRO=1 DELTA=1 H2DL=1"; do
  T=$(echo $X | tr -d '= '); echo "== $X"; env $X FAN=6 K=1600 KW=40 V=256 NTR=100000 S=16 ARMS=simple TAG=dec2_$T $P -u p1f_run.py
done
