#!/bin/bash
# P1-cap (c0, chat 14 GO 12-11): simple body capacity on real text. V256 NTR100k S16, K {800,1600,3200} x KW {20,40}. p1_run.py unchanged.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
for K in 800 1600 3200; do for KW in 20 40; do
  echo "== K=$K KW=$KW"; K=$K KW=$KW V=256 NTR=100000 S=16 ARMS=simple TAG=cap_K${K}_KW${KW} $P -u p1_run.py
done; done
