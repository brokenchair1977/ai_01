# HARDWARE ELI #1 (Mac 12-11, Brian authorised): ELI senses the REAL SoC temperature (macmon, sudoless) + its work backlog and
# chooses how many busy worker processes it runs (0/2/4/6). Body = v1_body, 1 tile, 4 output groups, route (a) strong write, fast
# plasticity off, spread potentiation, drive readout (rd 0: still code argmax - flagged). Physical events only:
#   E1 = CPU temp > CEIL after its own action;  E2 = backlog > BMAX (work arriving faster than it is done).
# Step: decide (short episode) -> run the action DT s -> read temp/backlog -> replay the same episode in full with the consequence:
# event -> the chosen group gets the strong write (erase); none -> preserve. Safety: temp >= TSTOP kills all workers and ends.
import os, sys, json, time, subprocess, numpy as np
from multiprocessing import Process, Value
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pure_body as body, cap_run as C, v1_body as V
LEVELS, DT, STEPS, CEIL, TSTOP, BMAX, ARRIVE = (0, 2, 4, 6), 3.0, int(os.environ.get('STEPS', 600)), float(os.environ.get('CEIL', 84)), 95.0, 8.0, 2.4
def busy(cnt):
    x = 0
    while True:
        for _ in range(200000): x += 1
        with cnt.get_lock(): cnt.value += 1
def temp():
    d = json.loads(subprocess.run(['macmon', 'pipe', '-s', '1', '-i', '400'], capture_output=True, text=True, timeout=20).stdout)
    return float(d['temp']['cpu_temp_avg']), float(d['cpu_usage_pct'])
def code(T, B, lv):
    p = np.zeros(25, np.int64); tb = int(np.clip((T - 60) / 3.5, 0, 9)); p[tb] = 1; p[min(tb + 1, 10)] = 1
    bb = int(np.clip(B / BMAX * 4, 0, 4)); p[12 + 2 * bb] = 1; p[13 + 2 * bb] = 1
    if lv: p[21 + lv] = 1
    return tb * 20 + bb * 4 + lv, p
if __name__ == '__main__':
    # HARDWARE ELI #2 (Mac 12-12): fixes #1's confounds. ONE calibration -> one shared CEIL; ELI and a YOKED body alternate in ABAB blocks of BLK
    # steps in the same run (same ambient drift). Yoked block replays the actions ELI chose in its previous block (same action mix, not contingent
    # on the sensed state); both bodies learn from the physical events that follow. Test: E1+E2 rate in ELI blocks < yoked blocks, growing over life.
    BLK = int(os.environ.get('BLK', 20))
    G, TH, PH, LUT = body.load('genome.npz'); TH = TH.copy(); TH[7] = 0; G = G.copy(); G[11] = 6
    PT = np.zeros((200, 25), np.int64)
    for T in range(10):
        for b in range(5):
            for l in range(4): i, p = code(60 + 3.5 * T + .1, b * BMAX / 4 + .01, l); PT[i] = p
    BOD = {}
    for nm, world in (('eli', 9000), ('yoked', 9001)):
        BOD[nm] = (world, list(V.birth(world, C.SEED, G, 25, 1, 0, 0, 1, 0, 4)), np.zeros((1, 4, V.KMAX), np.int64))
    def ep(nm, ctx, pres, short):
        world, S, lock = BOD[nm]; o = np.zeros(3, np.int64)
        V.episode(world, C.SEED, G, TH, PH, LUT, 25, C.CUE, C.BG, *S[:10], ctx, pres, 0, short, 0, 1, 0, 1, 0, 0, np.zeros(7, np.int64), o, C.S, 0, 0,
                  lock, 0, 2, np.ones(1, np.int64), np.ones(1, np.int64), S[10], 0, 0, 0, 0, PT)
        return int(o[0])
    cnt = Value('l', 0); procs = []; lv = 0; backlog = 0.0; log = []; last_eli = [0] * BLK
    try:
        cal = {}
        for nw in (0, 6, 0, 6):
            while len(procs) < nw: p = Process(target=busy, args=(cnt,), daemon=True); p.start(); procs.append(p)
            while len(procs) > nw: procs.pop().terminate()
            time.sleep(12); cal.setdefault(nw, []).append(temp()[0])
        for p in procs: p.terminate()
        procs = []
        if 'CEIL' not in os.environ: CEIL = (np.mean(cal[0]) + np.mean(cal[6])) / 2
        print('calibration idle', cal[0], 'full', cal[6], '-> shared CEIL', round(CEIL, 2), flush=True)
        T, U_ = temp(); cur_eli = []
        for step in range(STEPS):
            blk = step // BLK; nm = 'eli' if blk % 2 == 0 else 'yoked'
            ctx, _ = code(T, backlog, lv)
            S = BOD[nm][1]; snap = [x.copy() for x in S]
            a = ep(nm, ctx, 0, 1)
            for i, x in enumerate(snap): S[i][...] = x
            if nm == 'yoked': a = last_eli[step % BLK]
            else: cur_eli.append(a)
            if step % BLK == BLK - 1 and nm == 'eli': last_eli = cur_eli[-BLK:]
            nw = LEVELS[a]
            while len(procs) < nw: p = Process(target=busy, args=(cnt,), daemon=True); p.start(); procs.append(p)
            while len(procs) > nw: procs.pop().terminate()
            c0 = cnt.value; time.sleep(DT); done = (cnt.value - c0) / 1000.0
            backlog = max(0.0, backlog + ARRIVE - done)
            T, U_ = temp()
            e1 = T > CEIL; e2 = backlog > BMAX; ev = e1 or e2
            ep(nm, ctx, (a + 1) % 4 if ev else a, 0)
            if e2: backlog = BMAX / 2
            lv = a; log.append(dict(step=step, body=nm, T=round(T, 2), act=a, workers=nw, done=round(done, 2), backlog=round(backlog, 2), E1=int(e1), E2=int(e2)))
            if step % (2 * BLK) == 2 * BLK - 1:
                L = log[-2 * BLK:]; f = lambda b: sum(x['E1'] + x['E2'] for x in L if x['body'] == b)
                print(step + 1, 'T', round(T, 1), 'events eli', f('eli'), 'yoked', f('yoked'), flush=True)
                json.dump(dict(log=log, CEIL=CEIL, BLK=BLK), open('hw_eli2.json', 'w'))
            if T >= TSTOP: print('SAFETY STOP', T); break
    finally:
        for p in procs: p.terminate()
    json.dump(dict(log=log, CEIL=CEIL, BLK=BLK), open('hw_eli2.json', 'w'))
    for q in range(4):
        L = log[q * len(log) // 4:(q + 1) * len(log) // 4]
        r = {b: np.mean([x['E1'] + x['E2'] for x in L if x['body'] == b]) for b in ('eli', 'yoked')}
        print(f"quarter {q + 1}: event rate eli {r['eli']:.3f} yoked {r['yoked']:.3f} | mean T {np.mean([x['T'] for x in L]):.1f}")
