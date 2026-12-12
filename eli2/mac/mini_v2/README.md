# MINI ELI v2 (Mac, 12-12) — small test of ELI BIG's design
Round 1 (`mini_life_v1.py`, `lives/`): v0 (BIG's law), v2 (3 pools + graded word cells), v2nolong. 2M steps.
- Story top-1: v0 .19-.25, v2 / v2nolong .33-.36 (flat from 100k).
- Concept probes, seen and unseen top-5: about 0 in all arms. The long pool doesn't matter.

Round 2 (`mini_life.py`, `lives2/`):
- Controls (ties count half): bigram (seen5 .02), bag-8 (0) and whole-sentence prefix lookup (seen5 .97, unseen .035).
  The facts are learnable, but they need subject x position conjunction.
- Arms: lessons-only, GAIN 4/16, slow store (± sleep replay), v2mix (conjunctive pool), all combined.
- Unseen probes are binned by organ-code overlap with taught neighbours (`make_nbr.py`).

Hardware ELI #2 run 1 is INVALID: it calibrated under background load, so CEIL (64 °C) sat below the running temperature and E1 fired on ~100% of steps for both bodies.
