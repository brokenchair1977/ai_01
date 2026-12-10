# E3 derivation, checked symbolically (sympy) and by integer fuzz. Rule 4: theory -> symbolics -> small test -> bigger.
# Law under test: RG + TH[7]=0 + E1 (tz: xbar, e, h decays round toward zero) + E2 (det: Q48 weight, deterministic carry).
# CLAIM Q (quiet): if a contact has xbar=0, e=0, h=0, its cell does not spike (sp=0), and food=0, then in one tick:
#   Q1  xbar', e', h' stay exactly 0 (quiet stays quiet), and
#   Q2  dw = m16(TH5, so) + m16(TH6, ybar) =: G_t, which depends only on broadcasts, the same for every quiet contact.
# CLAIM W (sleep): over quiet ticks t0..t1-1, the Q48 weight obeys W_{t+1} = clamp(W_t + eta*G_t, 0, CAP). If the
#   un-clamped path W_t0 + (A_t - A_t0) stays in [0, CAP] for every t, the result is W_t0 + A_t1 - A_t0 exactly.
#   SUFFICIENT test at wake: W_t0 - (P_t1 - P_t0) >= 0 and W_t0 + (P_t1 - P_t0) <= CAP, with P = prefix sum of |eta*G|.
#   Otherwise: replay the sleep from the stored increments (exact fallback).
import sympy as sp_
import numpy as np

a, b, xb, xk, so, yb, c, food, w, e_, h, gl = sp_.symbols('a b xbar xk so ybar c food w e h gl', integer=True)
TH = sp_.symbols('TH0:16', integer=True); PH = sp_.symbols('PH0:4', integer=True)
m16 = lambda p, q: sp_.floor((p * q + 32768) / sp_.Integer(65536))

xb_l = xb + m16(gl, h)             # learning trace (N5a gate)
e_new = e_ + m16(PH[0], m16(xb_l, so)) + m16(PH[1], m16(xk, yb)) + m16(PH[2], m16(xb_l, yb)) + m16(PH[3], xk)
dw = (m16(TH[0], m16(xb_l, so)) + m16(TH[1], m16(xk, yb)) + m16(TH[2], m16(xb_l, yb)) + m16(TH[3], xk) + m16(TH[4], xb_l)
      + m16(TH[5], so) + m16(TH[6], yb) + m16(TH[7], w) + m16(TH[8], m16(xb_l, c)) + m16(TH[9], m16(m16(xb_l, c), c))
      + m16(TH[10], m16(food, e_new)) + m16(TH[11], m16(food, xb_l)) + m16(TH[12], m16(food, yb)) + m16(TH[13], food)
      + m16(TH[14], m16(food, w)) + m16(TH[15], e_new))
quiet = {xb: 0, xk: 0, e_: 0, h: 0, food: 0, TH[7]: 0}
dwq = sp_.simplify(dw.subs(quiet)); eq = sp_.simplify(e_new.subs(quiet))
print('Q2 symbolic: dw|quiet =', dwq)
print('Q1 symbolic: e_new|quiet =', eq, '(the decay term mtz(ae, 0) = 0 is added in the kernel; 0 + 0 = 0)')
assert dwq == m16(TH[5], so) + m16(TH[6], yb) and eq == 0

# mtz (toward zero) on 0 and the plateau update with h=0, no spike: h' = clamp(mtz(ap,0) + 0 - m16(kih, apl+tk), 0, 65536) = 0 as m16(kih, .) >= 0
mtz = lambda p, q: (p * q) >> 16 if q >= 0 else -((p * -q) >> 16)
rng = np.random.default_rng(0)
for _ in range(200000):
    ap_, kih = int(rng.integers(0, 65536)), int(rng.integers(0, 3 << 16)); pool = int(rng.integers(0, 1 << 20))
    hq = min(max(mtz(ap_, 0) + 0 - ((kih * pool + 32768) >> 16), 0), 65536)
    assert hq == 0
print('Q1 fuzz: quiet h stays 0 (200k random ap, kih, pools)')

# CLAIM W fuzz: clamped walk == fast path whenever the sufficient bound holds; count how often it holds near realistic scales
CAP = 65536 << 32; ok = fb = 0
for _ in range(20000):
    n = int(rng.integers(1, 300)); inc = rng.integers(-(1 << 34), 1 << 34, n); W0 = int(rng.integers(0, CAP))
    W = W0
    for d in inc: W = min(max(W + int(d), 0), CAP)
    P = int(np.abs(inc).sum())
    if W0 - P >= 0 and W0 + P <= CAP:
        assert W == W0 + int(inc.sum()); ok += 1
    else: fb += 1
print(f'W fuzz: fast path exact in {ok}/{ok + fb} sleeps (rest replay exactly)')
print('DERIVATION HOLDS: quiet contacts follow a broadcast-only additive law; the event form is exact with a bound check + replay.')

# CLAIM M (monotone): if every increment is >= 0 (TH5 >= 0 and TH6 >= 0, since so, ybar >= 0 always), the clamped walk from W in
# [0, CAP] equals min(W + sum, CAP) exactly: the lower clamp never engages, and once at CAP it stays there.
for _ in range(20000):
    n = int(rng.integers(1, 300)); inc = rng.integers(0, 1 << 36, n); W0 = int(rng.integers(0, CAP)); W = W0
    for d in inc: W = min(max(W + int(d), 0), CAP)
    assert W == min(W0 + int(inc.sum()), CAP)
print('M fuzz: monotone closed form exact in 20000/20000 sleeps (no replay needed when TH5, TH6 >= 0)')
