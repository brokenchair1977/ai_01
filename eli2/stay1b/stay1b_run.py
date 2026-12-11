# STAY1b (ECON env: 1 slot rent, 2 fixed K, 3 both) built on the STAY1 full run (frozen with PROTOCOL_STAY1.md). Copies only; no reward; nothing reads a score. python stay1_run.py smoke | full
# Economy = calibration midpoint (section 10a): flow window t0-9, split 3:1, gamma 1.1, rent = run cost, copy = 2000 run-ticks.
# Per test seed: FLOW (records its inflow); YOKED(seed i) replays the FLOW inflow of seed i+1 (cyclic) = income from a DIFFERENT copy.
# (A self-yoke is a perfect clone: same genome, rng and inputs -> same spikes -> same income -> identical to FLOW; smoke v1 showed it.)
# COPYERR0 (FLOW, mu 0); NOWORLD and LATE (t15-24) descriptive, H/4.
import sys, os, json, hashlib, time, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
GRID = dict(seeds=[920_000 + 11 * i for i in range(8)], H=2_000_000, H_desc=500_000, NS=64, gamma=1.1, e=3, g=1, nseed=16, log_every=1000,
            snaps=4, threads=3, ycap=16_000_000)
def params(late=False, mu=True):
    import stay1_arena as A
    K = 586; RUN = (1000 * K) // 600; MEM = RUN; size = 4 * A.NGEN + K * 128; NS, ga, e, g = GRID['NS'], GRID['gamma'], GRID['e'], GRID['g']
    Bh = 2 * ga * RUN; Q = int(ga * NS * RUN * g / (e + g)); FCAP = int(2 * A.TT * Bh * e / (e + g)); FLOW = max(FCAP // 4, 1)
    cb = max(1, int(2000 * RUN) // size); W0, W1 = (15, 25) if late else (0, 10)
    P = np.array([Q, 1000, 50, 200, 200, cb, 128, int(.01 * 2**32) if mu else 0, FLOW, FCAP, 50, int(.02 * 2**32), int(.3 * 2**32), MEM, W0, W1, int(os.environ.get('ECON', 0))], np.int64)
    return P, size * cb + 200_000
def one(seed, arm, H, YS=None, YI=None, YA=None):
    import stay1_arena as A, stay1_seed as S
    P, cthr = params(late=(arm == 'LATE'), mu=(arm != 'COPYERR0'))
    GEN0, LUT = S.seeds(cthr=cthr, cfrac=32768, nbank=200_000)
    world = {'FLOW': 1, 'COPYERR0': 1, 'LATE': 1, 'YOKED': 3, 'NOWORLD': 0}[arm]; ymode = {'FLOW': 1, 'YOKED': 2}.get(arm, 0)
    n = H // GRID['log_every']; LOG = np.zeros((n, 8), np.int64); GL = np.zeros((n, A.NGEN), np.int64); FL = np.zeros((A.NGEN, 32), np.int64)
    if ymode == 1: YS = np.zeros(GRID['ycap'], np.int64); YI = np.zeros(GRID['ycap'], np.int64); YA = np.zeros(GRID['ycap'], np.int64)
    elif ymode == 0: YS = YI = YA = np.zeros(1, np.int64)
    SG = np.zeros((GRID['snaps'], GRID['NS'], A.NGEN), np.int64); SA = np.zeros((GRID['snaps'], GRID['NS']), np.int64)
    t = time.time()
    o = A.run(seed, GRID['NS'], H, GEN0, GRID['nseed'], LUT, P, world, 1, 0, GRID['log_every'], LOG, GL, YS, YI, YA, ymode, FL, H // GRID['snaps'], SG, SA)
    yn = int(o[6]); assert not (ymode == 1 and yn >= GRID['ycap']), 'yoke buffer overflow'
    R = dict(seed=seed, arm=arm, H=H, sec=round(time.time() - t), LOG=LOG.tolist(), GLOG=GL.tolist(), FL=FL.tolist(), SNAPG=SG.tolist(), SNAPA=SA.tolist(),
             final_alive=o[1].tolist(), yoke_events=yn, yoke_lost=int(o[7]), yoke_delivered=int(o[8]), births=int(o[9]), deaths=int(o[10]),
             inflow_total=int(YA[:yn].sum()) if ymode == 1 else None)
    return R, ((YS[:yn].copy(), YI[:yn].copy(), YA[:yn].copy()) if ymode == 1 else None)
def job(a):
    os.environ['NUMBA_NUM_THREADS'] = str(GRID['threads'])
    seed, kind, H, Hd, y = a
    if kind == 'FLOW':
        rf, yy = one(seed, 'FLOW', H); return [rf], yy
    if kind == 'YOKED': return [one(seed, 'YOKED', H, *y)[0]], None
    return [one(seed, kind, H if kind == 'COPYERR0' else Hd)[0]], None
def runall(seeds, H, Hd, nproc):
    with Pool(nproc) as pool:
        A1 = pool.map(job, [(s, k, H, Hd, None) for s in seeds for k in ('FLOW', 'COPYERR0', 'NOWORLD')], chunksize=1)
        flows = {r[0][0]['seed']: r[1] for r in A1 if r[0][0]['arm'] == 'FLOW'}
        A2 = pool.map(job, [(s, 'YOKED', H, Hd, flows[seeds[(i + 1) % len(seeds)]]) for i, s in enumerate(seeds)], chunksize=1)
    R = [r for rr, _ in A1 for r in rr] + [r for rr, _ in A2 for r in rr]
    for i, r in enumerate([r for r in R if r['arm'] == 'YOKED']): r['yoke_source_seed'] = seeds[(seeds.index(r['seed']) + 1) % len(seeds)]
    return R
def digest(R): return hashlib.sha256(json.dumps(R, sort_keys=True).encode()).hexdigest()
if __name__ == '__main__':
    files = ['stay1b_run.py', 'stay1_arena.py', 'stay1_seed.py']
    print('setup sha256', hashlib.sha256(b''.join(open(os.path.join(HERE, f), 'rb').read() for f in files)).hexdigest(), flush=True)
    os.environ['NUMBA_NUM_THREADS'] = str(GRID['threads'])
    cmd = sys.argv[1]
    if cmd == 'smoke':
        R = runall(GRID['seeds'][:2], 20_000, 8_000, 2)
        for r in R: print(r['seed'], r['arm'], 'births', r['births'], 'deaths', r['deaths'], 'final alive', sum(r['final_alive']), 'yoke ev/lost/deliv', r['yoke_events'], r['yoke_lost'], r['yoke_delivered'], 'src', r.get('yoke_source_seed'))
        print('smoke hash', digest([{k: v for k, v in r.items() if k != 'sec'} for r in R]))
    elif cmd == 'full':
        R = runall(GRID['seeds'], GRID['H'], GRID['H_desc'], int(os.environ.get('NPROC', 4)))
        json.dump(dict(grid=GRID, results=R), open(os.path.join(HERE, f"s1b_econ{os.environ.get('ECON', 0)}_full.json"), 'w'))
        print('wrote s1_full.json', hashlib.sha256(open(os.path.join(HERE, f"s1b_econ{os.environ.get('ECON', 0)}_full.json"), 'rb').read()).hexdigest())
        print('results-only sha (sec stripped)', digest([{k: v for k, v in r.items() if k != 'sec'} for r in R]))
