# DCR rung 4 VIABILITY gate (Mac theory, via chat 14), measured BEFORE any rung-4 scoring. Logging only (dcr_body_log.py, same dynamics).
# d_k(t) = learned dw of the preserving output minus the other output, per contact k, per tick t of an episode (toward the lesson = +).
# mu: per-contact training d (episodes 0..999). sigma: spread of the same quantity in background-only delay episodes.
# For every window [a, a+T) inside an episode (T <= 60): signal = mean over contacts of the summed training d in the window (contacts
# selected on ODD training episodes as the top quartile by their window sum, measured on EVEN ones: no selection bias); noise = std over
# delay episodes x those contacts of the same window sum (empirical, no independence assumption). SNR = signal / noise.
# Viable iff max SNR >= 3. Also POPULATION-SUM SNR (all 600 contacts summed; chat 14 / Mac route b: slow state per output unit). Arms: none (ungated) and activity. 8 pilot worlds, seeds 126M (unused by any scored run).
import sys, os, json, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body_log as L
from dcr_run import genome, X_RG
NTR, NDL, SEED = 1000, 1000, 126_000_000
WIN = [(a, T) for T in (1, 2, 5, 10, 15, 20, 30, 45, 60) for a in range(0, 61 - T, 5 if T > 5 else 1)]


def life(args):
    s, gm = args
    G, TH, PH, LUT = genome(1.0); N = 25; cue, bg = L.Q32(.3), L.Q32(.02)
    role, Wc, w, U, E, sc = L.birth(s, SEED, G, N); pres = s % 2
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64)
    A = np.array([a for a, T in WIN]); B = np.array([a + T for a, T in WIN]); nW = len(WIN)
    odd = np.zeros((nW, L.KMAX)); even = np.zeros((nW, L.KMAX)); dsum = np.zeros((nW, L.KMAX)); dsq = np.zeros((nW, L.KMAX))
    n_odd = n_even = n_dl = 0
    pev = np.zeros(nW); psum = np.zeros(nW); psq = np.zeros(nW)                # POPULATION sum over all 600 contacts (Mac route b)
    for t in range(NTR + NDL):
        dl = t >= NTR; dwl = np.zeros((2, 60, L.KMAX), np.int64)
        ctx = L.rng32(SEED, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(L.KMAX, np.int64)
        L.episode(s, SEED, G, TH, PH, LUT, N, 0 if dl else cue, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, 1, 0, kcp, out,
                  60, 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc, X_RG, np.zeros(3, np.int64), 1 if dl else 0, np.zeros(4, np.int64),
                  np.zeros(3, np.int64), np.zeros((3, 2, 600), np.int64), np.zeros(2, np.int64), dwl)
        d = (dwl[pres] - dwl[1 - pres]).astype(np.float64)
        cs = np.vstack([np.zeros((1, L.KMAX)), np.cumsum(d, 0)])
        S = cs[B] - cs[A]                                                      # (nW, KMAX) window sums this episode
        P_ = S.sum(1)
        if dl: dsum += S; dsq += S * S; n_dl += 1; psum += P_; psq += P_ * P_
        elif t % 2: odd += S; n_odd += 1
        else: even += S; n_even += 1; pev += P_
    res = {}
    for i, wv in enumerate(WIN):
        sel = np.argsort(-odd[i])[:L.KMAX // 4]                                # top quartile chosen on odd training episodes
        sig = even[i, sel].mean() / n_even                                     # signal measured on even ones
        m = dsum[i, sel].sum() / (n_dl * len(sel)); v = dsq[i, sel].sum() / (n_dl * len(sel)) - m * m
        pm = psum[i] / n_dl; pv = psq[i] / n_dl - pm * pm
        res[f'{wv[0]}_{wv[1]}'] = (float(sig), float(np.sqrt(max(v, 0))), float(pev[i] / n_even), float(np.sqrt(max(pv, 0))))
    return res


if __name__ == '__main__':
    out = {}
    with Pool(4) as pool:
        for name, gm in (('none', 0), ('activity', 3)):
            R = pool.map(life, [(s, gm) for s in range(8)])
            best = None
            for wv in WIN:
                k = f'{wv[0]}_{wv[1]}'; sig = np.mean([r[k][0] for r in R]); noi = np.mean([r[k][1] for r in R])
                snr = sig / noi if noi > 0 else 0.0
                if best is None or snr > best[0]: best = (snr, wv, sig, noi)
            per_T = {}
            for T in (1, 2, 5, 10, 15, 20, 30, 45, 60):
                c = [(np.mean([r[f'{a}_{T}'][0] for r in R]) / max(np.mean([r[f'{a}_{T}'][1] for r in R]), 1e-9), a) for (a, TT) in WIN if TT == T]
                per_T[T] = max(c)
            pbest = max(((np.mean([r[f'{a}_{T}'][2] for r in R]) / max(np.mean([r[f'{a}_{T}'][3] for r in R]), 1e-9), (a, T)) for (a, T) in WIN))
            out[name] = dict(max_snr=best[0], window=best[1], signal=best[2], noise=best[3], best_per_T={T: [round(v[0], 3), v[1]] for T, v in per_T.items()},
                             pop_max_snr=float(pbest[0]), pop_window=pbest[1])
            print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(os.path.join(HERE, 'dcr4_viability.json'), 'w'), indent=1)
    print('PER-CONTACT (top quartile):', 'VIABLE' if max(o['max_snr'] for o in out.values()) >= 3 else 'NOT VIABLE (no window reaches SNR 3)', flush=True)
    print('POPULATION SUM (600 contacts):', 'VIABLE' if max(o['pop_max_snr'] for o in out.values()) >= 3 else 'NOT VIABLE', flush=True)
