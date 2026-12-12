#!/bin/bash
# BRAIN-EVOLUTION LADDER (chat 14 / Brian 12-12), 1M steps each, same metrics + unseen none/lo/hi bins. L1 nerve net = v2 (done).
# Wave A: L2 mushroom body, sparsity sweep (KW of 48000) + pressure. Wave B: L3 hippocampus, L4 CLS, each without / with pressure.
cd /Users/brian/ELI2_MACHINE/mini_v2
P=/Users/brian/ELI_Mac/.venv/bin/python
r() { n=$1; shift; env STEPS=1000000 GAIN=1 "$@" $P -u mini_life.py lives3/$n > lives3/$n.out 2>&1 & }
r mb_kw48 NT=3 ARM=mb KW=48; r mb_kw192 NT=3 ARM=mb KW=192; r mb_kw768 NT=3 ARM=mb KW=768; r mb_kw3072 NT=3 ARM=mb KW=3072
r mb_kw768_quiz NT=3 ARM=mb KW=768 QUIZ=1000; wait
r hip NT=3 ARM=hip SLEEP=20000; r hip_quiz NT=3 ARM=hip SLEEP=20000 QUIZ=1000
r cls NT=3 ARM=cls SLEEP=20000; r cls_quiz NT=3 ARM=cls SLEEP=20000 QUIZ=1000; wait
# Queen runs on Aster (chat 14, 12-12: 64 GB, pop 12, 600k lives) - not chained here.
[ -x run_round4.sh ] && ./run_round4.sh
