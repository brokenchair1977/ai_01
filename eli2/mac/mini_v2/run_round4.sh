#!/bin/bash
# ROUND 4 (chat 14 + ChatGPT audit, 12-12), after the ladder. 1M steps, GAIN 1 (lesson gain is diagnostic only), tissue off.
# Wave C: A local-tile kWTA vs global (mb), C grown conjunctions (v2mix GROW fail | budget | both; the fixed v2mix arm ran in round 2).
# Wave D: E quiz controls on mb KW768 (quiz + none ran in the ladder): delayed DA, random DA, 'is a'-only transfer; B parallel populations.
cd /Users/brian/ELI2_MACHINE/mini_v2
P=/Users/brian/ELI_Mac/.venv/bin/python
r() { n=$1; shift; env STEPS=1000000 GAIN=1 "$@" $P -u mini_life.py lives4/$n > lives4/$n.out 2>&1 & }
r mb_kw768_t64 NT=3 ARM=mb KW=768 TILES=64; r mb_kw192_t64 NT=3 ARM=mb KW=192 TILES=64
r v2mix_grow_fail NT=3 ARM=v2mix GROW=fail; r v2mix_grow_budget NT=3 ARM=v2mix GROW=budget; r v2mix_grow_both NT=3 ARM=v2mix GROW=both; wait
r mb_quiz_delay NT=3 ARM=mb KW=768 QUIZ=1000 QMODE=delay; r mb_quiz_random NT=3 ARM=mb KW=768 QUIZ=1000 QMODE=random
r mb_quiz_isa NT=3 ARM=mb KW=768 QUIZ=1000 QISA=1; r par NT=4 ARM=par SLEEP=20000; r par_quiz NT=3 ARM=par SLEEP=20000 QUIZ=1000; wait
# Wave E: G fatigue-triggered, internally generated sleep (fast store free-runs -> slow store), vs the text-replay ladder arms.
r hip_gensleep NT=4 ARM=hip SLEEPMODE=gen; r cls_gensleep NT=4 ARM=cls SLEEPMODE=gen; r cls_gensleep_quiz NT=4 ARM=cls SLEEPMODE=gen QUIZ=1000; wait
