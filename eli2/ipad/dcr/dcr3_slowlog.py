# DCR rung 3 slow-layer LOG (chat 14 request 12-11; logging only, the frozen design is untouched). Replays the rung-3 arms on the SAME
# seeds with dcr_body_log.py (identical dynamics + counters), verifies every world's probes and update count match the frozen run's json
# exactly, then reports slow-layer changes per episode (train / delay): M1 latch basin flips, M2 depth changes.
# Why (Brian's disk-tissue trial): only a rarely-changing slow layer may live on the SSD; fast state on disk ~3.5 TB/day.
import sys, os, json, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dcr3_run as R3, dcr_body_log as L

ACC = {'tr': np.zeros(2, np.int64), 'dl': np.zeros(2, np.int64), 'ntr': 0, 'ndl': 0}


class Shim:
    birth, probe, rng32, Q32, KMAX = L.birth, L.probe, L.rng32, L.Q32, L.KMAX

    @staticmethod
    def episode(*a):
        sl = np.zeros(2, np.int64); L.episode(*a, sl)
        key = 'dl' if a[38] else 'tr'; ACC[key] += sl; ACC['n' + key] += 1


R3.Q = Shim


def life(args):
    for k in ('tr', 'dl'): ACC[k][:] = 0
    ACC['ntr'] = ACC['ndl'] = 0
    r = R3.life(args)
    r['slow_tr'] = ACC['tr'].tolist(); r['slow_dl'] = ACC['dl'].tolist(); r['n_tr'] = ACC['ntr']; r['n_dl'] = ACC['ndl']
    return r


if __name__ == '__main__':
    phase = sys.argv[1]; G = R3.GRID
    ref = json.load(open(os.path.join(HERE, f'dcr3_{phase}.json')))
    seed, S = (G['seed1'], G['S1']) if phase == 'phase1' else (G['seed2'], G['S2'])
    arms = [a for a in ref if a.startswith('M')]
    out = {}; bad = 0
    with Pool(int(os.environ.get('NPROC', 4))) as pool:
        for a in arms:
            base = a[:-len('_yoked')] if a.endswith('_yoked') else a
            budgets = None
            if a.endswith('_yoked'):
                src = {r['s']: r for r in pool.map(life, [(s, base, seed, None, base) for s in range(S)])}
                budgets = {s: np.array(src[s]['counts'], np.int64) for s in range(S)}
            V = pool.map(life, [(s, a, seed, budgets[s] if budgets else None, base) for s in range(S)])
            refd = {r['s']: r for r in ref[a]}
            for v in V:
                rr = refd[v['s']]
                if v['updates'] != rr['updates'] or any(abs(v['P'][k] - rr['P'][str(k)]) > 1e-12 for k in v['P']): bad += 1
            ntr = np.mean([v['n_tr'] for v in V]); ndl = np.mean([v['n_dl'] for v in V])
            out[a] = dict(flips_per_ep_tr=float(np.mean([v['slow_tr'][0] for v in V]) / ntr), flips_per_ep_dl=float(np.mean([v['slow_dl'][0] for v in V]) / ndl),
                          depth_per_ep_tr=float(np.mean([v['slow_tr'][1] for v in V]) / ntr), depth_per_ep_dl=float(np.mean([v['slow_dl'][1] for v in V]) / ndl))
            print(a, json.dumps({k: round(x, 3) for k, x in out[a].items()}), flush=True)
    print('replay mismatches vs frozen run:', bad, flush=True)
    json.dump(dict(mismatches=bad, slow=out), open(os.path.join(HERE, f'dcr3_slowlog_{phase}.json'), 'w'), indent=1)
