#!/bin/bash
# HYBP1DSH (Mac 12-12): pure-pool word-cell delta, smaller step (less LMS noise): DSH 6, 8.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
for D in 6 8; do echo "== DSH=$D"; DSH=$D POOLS=1 WORDRO=1 DELTA=1 FAN=6 K=1600 KW=40 V=256 NTR=100000 S=16 ARMS=simple TAG=dsh_$D $P -u p1f_run.py; done
