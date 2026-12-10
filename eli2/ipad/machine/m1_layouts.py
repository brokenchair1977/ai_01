# M1: the RG neuron's MACHINE LAYOUT bench (iPad session; runs on whatever host executes it, which is named in every result).
# Same topology, same integer math (RG + TH[7]=0, spec v0.3 + input-reset + learning gate), three memory layouts:
#   dense : claws as a dense KMAX x N matrix; every tick scans all of it (the reference shape).
#   sparse: claws as CSR by input line; only lines that spiked this tick push into their cells (event-driven drive).
#   tile  : AoS, one 64-byte record per cell (v,dth,h,sp,spl,xbar,e,w) = one cache line; tiles of 10 = 10 lines;
#           each cell gathers its own 16 claws (cell-centric); tile pools are computed from the records.
# Learning stays dense in time in all three: per-contact stochastic rounding makes skipping a tick NOT bit-exact.
# All three must reproduce the RG hash bd0c1b26… and identical holdout arrays before any timing counts.
import sys, os, re, time, json, hashlib, platform, subprocess
import numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2)
import eli2_body as B
from eli2_body import rng32, m16, clamp, birth

RG_HASH = 'bd0c1b2611ee1b25dc51b36d29dc25a68b5e5d20e989f57486c40e19c356f783'
KMAX = 600

SRC = '''
@njit(cache=True)
def trials_LAYOUT(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, lines, CL, ST, sc, resp, types, rst, gl, lptr, lidx, lval, cptr, cidx, cval):
    av, aa, ba, ax, ay, ac, ae, wus, bsl = G[0], G[1], G[2], G[3], G[4], G[5], G[6], G[7], G[9]
    K, thr, akc, hk, gapl = G[10], G[13], G[15], G[16], G[17]
    gpl, ap, kih, gti, eta = G[18], G[19], G[20], G[21], G[22]
    NT = 60
    neg = (s % 2) == 0
    vo, ao, ybar, c, apl, tick = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]
    lineA, lineB, lineD = lines[0], lines[1], lines[2]
    x = np.zeros(N, np.int64); u = np.zeros(600, np.int64); ti = np.zeros(NT, np.int64)
    us = 20 + gap if gap > 0 else 15
    T = T_fixed if T_fixed > 0 else us + 20
    for tr in range(ntr):
        tick += 1
        ty = rng32(seed, s, tick, 3_000_000) % 3
        don = 1 if (decoy and rng32(seed, s, tick, 3_000_001) < 2147483648) else 0
        bon = 1 if (burst and rng32(seed, s, tick, 3_000_002) < 2147483648) else 0
        b0 = rng32(seed, s, tick, 3_000_003) % max(us - 10, 1)
        rew = 1 if ((ty < 2) == neg) else 0
        r = np.int64(0)
        for t in range(T):
            if t > 0: tick += 1
            for n in range(N):
                mk = lineA[n] if ty == 0 else (lineB[n] if ty == 1 else (lineA[n] | lineB[n]))
                rate = bg_q32
                if t < 20 and mk: rate += cue_q32
                if don and lineD[n] and 20 <= t < 30: rate += 1288490189
                if bon and b0 <= t < b0 + 10: rate += 987842478
                x[n] = 1 if rng32(seed, s, tick, n) < rate else 0
            food = 65536 if (rew and us <= t < us + 8) else 0
            #DRIVE#
            nsl = np.int64(0)
            for k in range(600): nsl += SPL(k)
            apl = m16(32768, apl) + (nsl << 16) // K
            for tt in range(NT):
                a_ = np.int64(0)
                for j in range(10): a_ += SPL(tt * 10 + j)
                ti[tt] = (a_ << 16) // 10
            for k in range(600):
                tk = ti[k // 10]
                vk = m16(akc, V(k)) + u[k] - m16(gapl, apl) + m16(thr, m16(gpl, H(k)) - m16(gti, tk))
                f_ = 1 if (k < K and vk > thr + DTH(k)) else 0
                if f_: vk = 0
                SET_V(k, vk); SET_SP(k, f_)
                hk_ = H(k)
                if rst != 0 and u[k] > 0: hk_ = hk_ - m16(rst, hk_)
                SET_H(k, clamp(m16(ap, hk_) + 65536 * f_ - m16(kih, apl + tk), 0, 65536))
                SET_DTH(k, clamp(DTH(k) + m16(hk, f_ * 65536 - 2621), -m16(58982, thr), 20 * 65536))
            uo = np.int64(0)
            for k in range(600):
                if SP(k): uo += W(k)
            idx = uo >> 8
            fo = LUT[idx] if idx <= 16383 else LUT[16383] + m16(bsl, uo - (16383 << 8))
            vo = m16(av, vo) + fo + m16(wus, food)
            spo = 1 if vo > 65536 + ao else 0
            if spo: vo = 0
            ao = m16(aa, ao) + m16(ba, spo * 65536)
            if t < us: r += spo
            ybar = m16(ay, ybar) + 65536 * spo
            c = m16(ac, c) + (65536 - ac) * spo
            so = 65536 * spo
            for k in range(600):
                xk = 65536 * SP(k)
                xb = m16(ax, XBAR(k)) + xk; SET_XBAR(k, xb)
                if gl != 0: xb = xb + m16(gl, H(k))
                ek = m16(ae, E(k)) + m16(PH[0], m16(xb, so)) + m16(PH[1], m16(xk, ybar)) + m16(PH[2], m16(xb, ybar)) + m16(PH[3], xk)
                ek = clamp(ek, -655360, 655360); SET_E(k, ek)
                if plast:
                    wk = W(k)
                    dw = (m16(TH[0], m16(xb, so)) + m16(TH[1], m16(xk, ybar)) + m16(TH[2], m16(xb, ybar)) + m16(TH[3], xk)
                          + m16(TH[4], xb) + m16(TH[5], so) + m16(TH[6], ybar) + m16(TH[7], wk)
                          + m16(TH[8], m16(xb, c)) + m16(TH[9], m16(m16(xb, c), c)) + m16(TH[10], m16(food, ek))
                          + m16(TH[11], m16(food, xb)) + m16(TH[12], m16(food, ybar)) + m16(TH[13], food)
                          + m16(TH[14], m16(food, wk)) + m16(TH[15], ek))
                    prod = eta * dw
                    dlt = prod >> 32
                    if (prod & 0xFFFFFFFF) > rng32(seed, s, tick, 1_000_000 + k): dlt += 1
                    SET_W(k, clamp(wk + dlt, 0, 65536))
            for k in range(600): SET_SPL(k, SP(k))
        resp[tr] = r; types[tr] = ty
    sc[0], sc[1], sc[2], sc[3], sc[4], sc[5] = vo, ao, ybar, c, apl, tick
'''
FIELDS = dict(V=0, DTH=1, H=2, SP=3, SPL=4, XBAR=5, E=6, W=7)
DRIVE = {
    'dense': '''for k in range(600):
                acc = np.int64(0)
                for n in range(N):
                    if x[n]: acc += CL[k, n]
                u[k] = acc''',
    'sparse': '''for k in range(600): u[k] = 0
            for n in range(N):
                if x[n]:
                    for j in range(lptr[n], lptr[n + 1]): u[lidx[j]] += lval[j]''',
    'tile': '''for k in range(600):
                acc = np.int64(0)
                for j in range(cptr[k], cptr[k + 1]):
                    if x[cidx[j]]: acc += cval[j]
                u[k] = acc''',
}


def make(layout):
    src = SRC.replace('LAYOUT', layout).replace('#DRIVE#', DRIVE[layout])
    for f, i in FIELDS.items():   # ST is [8, KMAX] (SoA rows) for dense/sparse, [KMAX, 8] (AoS: one cache line per cell) for tile
        acc = f'ST[{{}}, {i}]' if layout == 'tile' else f'ST[{i}, {{}}]'
        src = re.sub(rf'\bSET_{f}\((k)\s*,\s*', lambda m: acc.format('k') + ' = (', src)
        src = re.sub(rf'\b{f}\(([^()]*)\)', lambda m: acc.format(m.group(1)), src)
    # close the SET_ assignments: 'ST[..] = (expr)' -> the original ')' of SET_ closes the paren we opened
    ns = {}
    code = 'import numpy as np\nfrom numba import njit\nfrom eli2_body import rng32, m16, clamp\n' + src
    path = os.path.join(HERE, f'_gen_{layout}.py')
    if not os.path.exists(path) or open(path).read() != code: open(path, 'w').write(code)
    import importlib; sys.path.insert(0, HERE)
    return getattr(importlib.import_module(f'_gen_{layout}'), f'trials_{layout}')


TRIALS = {L: make(L) for L in DRIVE}


def structures(Wc, N):
    lptr = np.zeros(N + 1, np.int64); li, lv = [], []
    for n in range(N):
        ks = np.nonzero(Wc[:, n])[0]; li += ks.tolist(); lv += Wc[ks, n].tolist(); lptr[n + 1] = len(li)
    cptr = np.zeros(KMAX + 1, np.int64); ci, cv = [], []
    for k in range(KMAX):
        ns_ = np.nonzero(Wc[k])[0]; ci += ns_.tolist(); cv += Wc[k, ns_].tolist(); cptr[k + 1] = len(ci)
    return lptr, np.array(li, np.int64), np.array(lv, np.int64), cptr, np.array(ci, np.int64), np.array(cv, np.int64)


def rg_law():
    G, TH, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    G = G.copy(); G[18], G[19], G[20] = 98304, 65208, 49152
    TH = TH.copy(); TH[7] = 0
    return G, TH, PH, LUT, 32768, 65536      # rst, gl


def life(layout, s, seed, law, N, cue, bg, gap, dec, bur, ntr, Tf, plast=1):
    G, TH, PH, LUT, rst, gl = law
    lines, Wc, w, U, sc = birth(s, seed, G, N, 0)
    ST = np.zeros((8, KMAX), np.int64)
    ST[0], ST[1], ST[2], ST[3], ST[4], ST[5], ST[6], ST[7] = U[0], U[1], U[2], U[3], U[4], U[5], U[6], w
    if layout == 'tile': ST = np.ascontiguousarray(ST.T)
    lptr, lidx, lval, cptr, cidx, cval = structures(Wc, N)
    resp = np.zeros(ntr, np.int64); types = np.zeros(ntr, np.int64)
    TRIALS[layout](s, seed, G, TH, PH, LUT, N, B.Q32(cue), B.Q32(bg), gap, dec, bur, ntr, Tf, plast, lines, Wc, ST, sc, resp, types,
                   rst, gl, lptr, lidx, lval, cptr, cidx, cval)
    wout = ST[:, 7].copy() if layout == 'tile' else ST[7].copy()
    return resp, types, wout, sc[5]


def host():
    """Portable host description (Linux lscpu, macOS sysctl, else platform). Set ELI_HOST_LABEL to name the machine (e.g. 'Aster1', 'Mac M5', 'iPad')."""
    cpu = ''
    try:
        if platform.system() == 'Darwin':
            cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
        else:
            cpu = next((l.split(':', 1)[1].strip() for l in subprocess.run(['lscpu'], capture_output=True, text=True).stdout.splitlines()
                        if l.startswith('Model name')), '')
    except Exception:
        pass
    try: load = [round(x, 2) for x in os.getloadavg()]
    except Exception: load = None
    return dict(label=os.environ.get('ELI_HOST_LABEL', 'unlabelled (set ELI_HOST_LABEL)'), node=platform.node(), os=platform.system(),
                arch=platform.machine(), cpu=cpu or platform.processor(), cores=os.cpu_count(), loadavg_at_start=load,
                python=platform.python_version(), numpy=np.__version__)

if __name__ == '__main__':
    law = rg_law(); out = dict(host=host(), check={}, timing={})
    # 1. fingerprint: every layout must reproduce the RG hash and identical holdout arrays
    for L in DRIVE:
        r, y, w, _ = life(L, 1, 1, law, 25, .3, .02, 0, 0, 0, 10, 0)
        hx = hashlib.sha256(r.tobytes() + y.tobytes() + w.tobytes()).hexdigest()
        same = True
        for name, (N, cue, gap, dec, bur, Tf) in B.CONDS.items():
            for s in range(4):
                a = life('dense', s, 101_000_000, law, N, cue, .02, gap, dec, bur, 30, Tf)
                b = life(L, s, 101_000_000, law, N, cue, .02, gap, dec, bur, 30, Tf)
                same &= all(np.array_equal(p, q) for p, q in zip(a[:3], b[:3]))
        out['check'][L] = dict(hash=hx, hash_ok=hx == RG_HASH, holdout_arrays_equal_dense=bool(same))
        print(L, out['check'][L], flush=True)
    if not all(v['hash_ok'] and v['holdout_arrays_equal_dense'] for v in out['check'].values()):
        print('FINGERPRINT FAILURE: no timing reported'); json.dump(out, open(os.path.join(HERE, 'm1_result.json'), 'w'), indent=1); sys.exit(1)
    # 2. timing: one world, single thread, 90 trials of gap45 (T=85), input density swept by the background rate bg
    for bg in (.005, .02, .05, .1, .2, .4, .8):
        row = {}
        for L in DRIVE:
            best = 1e9
            for rep in range(3):
                t0 = time.perf_counter(); _, _, _, ticks = life(L, 0, 7, law, 25, .3, bg, 45, 0, 0, 90, 0); dt = time.perf_counter() - t0
                best = min(best, dt)
            row[L] = dict(ticks_per_s=int(ticks / best), ns_per_tick=round(best / ticks * 1e9))
        out['timing'][f'bg{bg}'] = row; print('bg', bg, json.dumps(row), flush=True)
    json.dump(out, open(os.path.join(HERE, 'm1_result.json'), 'w'), indent=1)
