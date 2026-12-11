# MAC DCR-GATE COPY (env AMODE 3/5/6, AGP floor gene; matcher unchanged) built on the MAC LOGGING-ONLY COPY of Codex long_active.py (12-10): adds per-tick REALIZED nonzero updates (tlog[0]) and GATE-OPEN contact-slots
# (tlog[1]) for the accepted activity/random runs only. Results fields unchanged; extra field 'timing'.
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pure_body as body
import os
AMODE = int(os.environ.get('AMODE', 3)); AGP = int(os.environ.get('AGP', 1))

ROOT = Path(__file__).resolve().parent
SEED = 83004117
TRAIN = 1000
DELAY = 128
REPS = 48
CUE, BG = body.Q32(.3), body.Q32(.02)
FULL = 1 << 32


def trial(world, law, fixed, state, context, mode, threshold, cap=-1, salt=0, gp=1, tfS=0,
          cue=CUE, plastic=1, consequence=-1):
    G, TH, PH, LUT = law
    role, wiring = fixed
    w, U, E, sc = state
    counter = np.zeros(3, np.int64)
    tl = np.zeros((2, 60), np.int64); trial.last = tl; trial.cnt = counter
    trial_out = np.zeros(18, np.int64); trial.out = trial_out
    body.episode(world, SEED, G, TH, PH, LUT, 25, cue, BG, role, wiring, w, U, E, sc,
                 context, world % 2, consequence, 0, plastic, 0,
                 np.zeros(body.KMAX, np.int64), trial_out, 60, 35, 31,
                 0, np.zeros((2, 5), np.int64), 0, plastic, mode, gp, 1, threshold,
                 counter, cap, salt, tl, tfS)
    return int(counter[2])


def recall(world, law, fixed, state, bank=0):
    G, TH, PH, LUT = law
    result = np.zeros(4, np.int64)
    body.probe(world, SEED, G, TH, PH, LUT, 25, CUE, BG, *fixed, *state,
               world % 2, 2, 900000000 + bank * 1000000, REPS, result)
    return int(sum(result[:2]))


def pair_step(world, law, fixed, activity, random, context, threshold, probability, cue, consequence):
    retries = clipped = 0
    event = [x.copy() for x in activity]
    target = trial(world, law, fixed, event, context, AMODE, threshold, gp=AGP, cue=cue, consequence=consequence)
    pair_step.ev = trial.last
    # Reuse one independent ranking per trial. The external matcher sees counts only.
    # Find a rate near the target, then cap actual nonzero changes at the target.
    rate = probability
    high = FULL
    low = 0
    for attempt in range(5):
        candidate = [x.copy() for x in random]
        n = trial(world, law, fixed, candidate, context, 4, rate, salt=17, cue=cue, consequence=consequence)
        if n >= target:
            high = min(high, rate)
            if n <= target * 1.12 + 12:
                break
        else:
            low = max(low, rate)
        rate = (low + high) // 2
    rate = high
    candidate = [x.copy() for x in random]
    n = trial(world, law, fixed, candidate, context, 4, rate, target, 17, cue=cue, consequence=consequence)
    pair_step.ca = trial.last
    if n < target:
        retries += 1
        candidate = [x.copy() for x in random]
        n = trial(world, law, fixed, candidate, context, 4, FULL, target, 17, cue=cue, consequence=consequence)
        pair_step.ca = trial.last
    if n < target:
        clipped += target - n
        target = n
        event = [x.copy() for x in activity]
        n_event = trial(world, law, fixed, event, context, AMODE, threshold, target, gp=AGP, cue=cue, consequence=consequence)
        pair_step.ev = trial.last
        assert n_event == target
    assert n == target
    return event, candidate, rate, target, retries, clipped


def life(job):
    world, threshold, train, delay = job
    G, TH, PH, LUT = body.load(str(ROOT / 'genome.npz'))
    TH = TH.copy()
    TH[7] = 0
    law = (G, TH, PH, LUT)
    role, Wc, *initial = body.birth(world, SEED, G, 25)
    fixed = role, Wc
    activity, random = ([x.copy() for x in initial] for _ in range(2))
    before = recall(world, law, fixed, initial)
    total = 0
    probability = FULL // 2
    retries = clipped = 0
    TL = np.zeros((2, 2, 2, 60), np.int64)   # phase(train, delay) x arm(activity, random) x (realized, gate-open) x t
    for episode in range(train):
        context = int(body.rng32(SEED, world, episode, 8_000_000) % 2)
        activity, random, probability, count, retry, clip = pair_step(
            world, law, fixed, activity, random, context, threshold, probability, CUE, -1)
        total += count
        TL[0, 0] += pair_step.ev; TL[0, 1] += pair_step.ca
        retries += retry
        clipped += clip
    immediate = [recall(world, law, fixed, x) for x in (activity, random)]
    delay_updates = delay_clipped = 0
    for _ in range(delay):
        activity, random, probability, count, _, clip = pair_step(
            world, law, fixed, activity, random, 0, threshold, probability, 0, 0)
        delay_updates += count
        TL[1, 0] += pair_step.ev; TL[1, 1] += pair_step.ca
        delay_clipped += clip
    delayed = [recall(world, law, fixed, x) for x in (activity, random)]
    return dict(world=world, threshold=threshold, baseline=before, immediate=immediate,
                delayed=delayed, updates=total, clipped_updates=clipped,
                delay_updates=delay_updates, delay_clipped=delay_clipped,
                timing=TL.tolist())


def evaluate(pool, worlds, genes, n, delay):
    return pool.map(life, [(w, g, n, delay) for g in genes for w in worlds])


def evolve(pool, rounds):
    worlds = list(range(20, 28))
    parent = 0
    history = []
    for step in (512, 256, 128, 64)[:rounds]:
        genes = [parent, parent + step, parent - step]
        rows = evaluate(pool, worlds, genes, TRAIN, DELAY)
        sums = [sum(r['delayed'][0] - r['delayed'][1] for r in rows if r['threshold'] == g)
                for g in genes]
        parent = genes[int(np.argmax(sums))]
        history.append(dict(genes=genes, sums=sums, parent=parent))
    return parent, history


if __name__ == '__main__':
    stage, path = sys.argv[1:3]
    parent = int(sys.argv[4])
    start = int(sys.argv[5])
    size = int(sys.argv[6])
    with Pool(int(sys.argv[3])) as pool:
        result = evaluate(pool, range(start, start + size), [parent], TRAIN, int(stage))
    Path(path).write_text(json.dumps(result, indent=2))
