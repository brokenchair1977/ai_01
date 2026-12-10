# E3: EXACT event-driven learning for the RG + TH7=0 + E1(tz) + E2(det) law. Derivation: e3_symbolic.py.
# Quiet contacts (xbar = e = h = 0, no spike, no food) are skipped. They owe a broadcast-only increment eta*G_t per tick, kept as
# a global prefix sum A (and P = prefix of |inc| for the clamp bound). On wake: fast exact add if the bound proves no clamp,
# else exact replay from the ring of increments. Food ticks wake everyone. Every R ticks all contacts sync (keeps prefixes small).
# Proof obligation: dense (eli2_neuron with tz=det=1) and this event form give the SAME hash on every world tested.
import sys, os, re, importlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import eli2_neuron as NR

src = open(NR.__file__).read()
t0 = src.index('@njit(cache=True)\ndef trials'); t1 = src.index('@njit(cache=True)\ndef world_life')
tr = src[t0:t1].replace('def trials(', 'def trials_ev(').replace('types, X):', 'types, X, R, stat):')
tr = tr.replace("    rem = np.zeros(KMAX, np.int64)",
"""    rem = np.zeros(KMAX, np.int64)
    CAP = np.int64(65536) << 32
    J0 = np.zeros(KMAX, np.int64); A0 = np.zeros(KMAX, np.int64); P0 = np.zeros(KMAX, np.int64)
    INC = np.zeros(R, np.int64); A = np.int64(0); P = np.int64(0); jj = np.int64(0)
    awake = np.zeros(KMAX, np.int64)
    mono = TH[5] >= 0 and TH[6] >= 0                                       # all deferred increments >= 0: closed form min(W + dA, CAP)""", 1)
WAKE = "wake(KK, w, rem, J0, A0, P0, INC, A, P, jj, CAP, stat, mono)"
old6 = """            for k in range(KMAX):
                if sp[k]: uo += w[k]"""
assert old6 in tr
tr = tr.replace(old6, """            if jj >= R:                                                  # epoch end: sync everyone, reset prefixes
                for KK in range(KMAX):
                    """ + WAKE + """
                for KK in range(KMAX): J0[KK] = 0; A0[KK] = 0; P0[KK] = 0
                A = np.int64(0); P = np.int64(0); jj = np.int64(0); stat[3] += 1
            for k in range(KMAX):
                if sp[k]:
                    KK = k
                    """ + WAKE + """
                    uo += w[k]""")
old7 = "            for k in range(KMAX):\n                xk = 65536 * sp[k]"
assert old7 in tr
tr = tr.replace(old7, """            so_g = 65536 * spo
            inc = eta * (m16(TH[5], so_g) + m16(TH[6], ybar))
            for k in range(KMAX):
                if food == 0 and sp[k] == 0 and xbar[k] == 0 and e[k] == 0 and h[k] == 0:
                    awake[k] = 0; continue                                   # quiet: owes inc for this tick (deferred)
                awake[k] = 1; stat[2] += 1
                KK = k
                """ + WAKE + """
                xk = 65536 * sp[k]""")
oldt = "            touched += KMAX\n"
assert oldt in tr
tr = tr.replace(oldt, """            INC[jj] = inc; A += inc; P += abs(inc); jj += 1
            for k in range(KMAX):
                if awake[k]: J0[k] = jj; A0[k] = A; P0[k] = P
            touched += KMAX
""")
oldend = "        resp[tr] = r; types[tr] = ty\n"
tr = tr.replace(oldend, oldend + """    for KK in range(KMAX):
        """ + WAKE + "\n", 1)
WAKE_FN = """
@njit(inline='always')
def wake(KK, w, rem, J0, A0, P0, INC, A, P, j, CAP, stat, mono):
    W_ = (w[KK] << 32) + rem[KK]
    if J0[KK] < j:
        dP = P - P0[KK]
        if mono:
            W_ = min(W_ + (A - A0[KK]), CAP); stat[0] += 1
        elif W_ - dP >= 0 and W_ + dP <= CAP:
            W_ = W_ + (A - A0[KK]); stat[0] += 1
        else:
            for i_ in range(J0[KK], j):
                W_ = W_ + INC[i_]
                if W_ < 0: W_ = np.int64(0)
                elif W_ > CAP: W_ = CAP
            stat[1] += 1
        w[KK] = W_ >> 32; rem[KK] = W_ & 0xFFFFFFFF
    J0[KK] = j; A0[KK] = A; P0[KK] = P

"""
code = src[:t0] + WAKE_FN + tr + '''
@njit(cache=True)
def world_life_ev(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, X, R, stat):
    lines, Wc, w, U, sc = birth(s, seed, G, N, 0)
    resp = np.zeros(ntr, np.int64); types = np.zeros(ntr, np.int64)
    trials_ev(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, 1, lines, Wc, w, U, sc, resp, types, X, R, stat)
    return resp, types, w
'''
p = os.path.join(HERE, '_gen_e3.py')
if not os.path.exists(p) or open(p).read() != code: open(p, 'w').write(code)
EV = importlib.import_module('_gen_e3')
