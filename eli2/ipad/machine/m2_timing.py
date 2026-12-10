# M2: deliberately ALTERED timing/communication arm (separate from M1; hashes change by design except at d=1).
# What happens to RG's function if parts of the body hear each other late, as they would across cores, tiles or CPU<->GPU?
#   pool_d : the global (APL) and tile inhibition pools read spikes from d ticks ago (d=1 = the kernel as written).
#   bcast_d: the contacts hear the output's broadcast (spo, ybar, c) and the food/modulator d-1 ticks late (d=1 = as written).
# d=1 must reproduce the RG hash; d>1 gets a new hash and a holdout score (S=1024, fresh seeds 105M) vs RG, plus a learning-OFF row.
import sys, os, json, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import m1_layouts as M
import eli2_body as B

DMAX = 8
base = M.SRC.replace('#DRIVE#', M.DRIVE['dense'])
for f, i in M.FIELDS.items():
    import re
    base = re.sub(rf'\bSET_{f}\((k)\s*,\s*', lambda m: f'ST[{i}, k] = (', base)
    base = re.sub(rf'\b{f}\(([^()]*)\)', lambda m: f'ST[{i}, {m.group(1)}]', base)
base = base.replace('lptr, lidx, lval, cptr, cidx, cval):', 'lptr, lidx, lval, cptr, cidx, cval, dpool, dbc, RING, BC):')
# pool delay: ring of past spike vectors; pools read RING[(tick - dpool) % 8]
base = base.replace('for k in range(600): nsl += ST[4, k]', 'for k in range(600): nsl += RING[(tick - dpool) % 8, k]')
base = base.replace('for j in range(10): a_ += ST[4, tt * 10 + j]', 'for j in range(10): a_ += RING[(tick - dpool) % 8, tt * 10 + j]')
base = base.replace('for k in range(600): ST[4, k] = (ST[3, k])', 'for k in range(600):\n                ST[4, k] = (ST[3, k]); RING[tick % 8, k] = ST[3, k]')
# broadcast delay: the contacts use (so, ybar, c, food) from dbc-1 ticks ago
base = base.replace('            so = 65536 * spo\n',
                    '            so = 65536 * spo\n'
                    '            BC[tick % 8, 0] = so; BC[tick % 8, 1] = ybar; BC[tick % 8, 2] = c; BC[tick % 8, 3] = food\n'
                    '            q = (tick - (dbc - 1)) % 8\n'
                    '            so_ = BC[q, 0]; yb_ = BC[q, 1]; c_ = BC[q, 2]; fd_ = BC[q, 3]\n')
body = base.split('            for k in range(600):\n                xk = 65536')
tail = body[1]
for a, b_ in (('so)', 'so_)'), ('ybar)', 'yb_)'), ('m16(xb, c)', 'm16(xb, c_)'), (', c), c)', ', c_), c_)'), ('m16(food, ', 'm16(fd_, '), ('m16(TH[13], food)', 'm16(TH[13], fd_)')):
    tail = tail.replace(a, b_)
SRC2 = body[0] + '            for k in range(600):\n                xk = 65536' + tail
SRC2 = SRC2.replace('trials_LAYOUT', 'trials_delay')
code = 'import numpy as np\nfrom numba import njit\nfrom eli2_body import rng32, m16, clamp\n' + SRC2
_p = os.path.join(HERE, '_gen_delay.py')
if not os.path.exists(_p) or open(_p).read() != code: open(_p, 'w').write(code)
import importlib; TR = importlib.import_module('_gen_delay').trials_delay


def life(s, seed, law, N, cue, bg, gap, dec, bur, ntr, Tf, plast, dpool, dbc):
    G, TH, PH, LUT, rst, gl = law
    lines, Wc, w, U, sc = M.birth(s, seed, G, N, 0)
    ST = np.zeros((8, 600), np.int64)
    for i in range(7): ST[i] = U[i]
    ST[7] = w
    RING = np.zeros((8, 600), np.int64); BC = np.zeros((8, 4), np.int64)
    z = np.zeros(1, np.int64)
    resp = np.zeros(ntr, np.int64); types = np.zeros(ntr, np.int64)
    TR(s, seed, G, TH, PH, LUT, N, B.Q32(cue), B.Q32(bg), gap, dec, bur, ntr, Tf, plast, lines, Wc, ST, sc, resp, types, rst, gl, z, z, z, z, z, z,
       dpool, dbc, RING, BC)
    return resp, types, ST[7].copy()


from numba import njit, prange


def holdout(law, dpool, dbc, S, seed0, plast=1):
    out = {}
    for i, (name, (N, cue, gap, dec, bur, Tf)) in enumerate(B.CONDS.items()):
        R = np.zeros((S, 90), np.int64); Y = np.zeros((S, 90), np.int64)
        for s in range(S):
            R[s], Y[s], _ = life(s, seed0 + 104729 * i, law, N, cue, .02, gap, dec, bur, 90, Tf, plast, dpool, dbc)
        out[name] = B.score(R, Y, 30)
    out['score'] = round(float(np.mean([(a + b) / 2 for a, b in out.values()])), 4)
    return out


if __name__ == '__main__':
    law = M.rg_law(); res = dict(host=M.host(), arms={})
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    arms = [('RG (d=1)', 1, 1), ('pool_d2', 2, 1), ('pool_d4', 4, 1), ('pool_d8', 8, 1), ('bcast_d2', 1, 2), ('bcast_d4', 1, 4), ('bcast_d8', 1, 8), ('both_d4', 4, 4)]
    for name, dp, db in arms:
        r, y, w = life(1, 1, law, 25, .3, .02, 0, 0, 0, 10, 0, 1, dp, db)
        hx = hashlib.sha256(r.tobytes() + y.tobytes() + w.tobytes()).hexdigest()
        if name.startswith('RG'): assert hx == M.RG_HASH, 'd=1 must equal RG'
        t = time.time(); on = holdout(law, dp, db, S, 105_000_000)
        row = dict(hash=hx, on=on, sec=round(time.time() - t))
        if name.startswith(('RG', 'both')): row['off'] = holdout(law, dp, db, S, 105_000_000, plast=0)
        res['arms'][name] = row; print(name, json.dumps(row), flush=True)
        json.dump(res, open(os.path.join(HERE, 'm2_result.json'), 'w'), indent=1)
