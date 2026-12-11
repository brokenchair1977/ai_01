# Ceiling check for thermal stage 2 (no body): in-range of (a) an oracle that sees load and picks a safe action when one exists,
# (b) the fixed sensed rule hot->HIGH, cool->LOW, (c) the rule using temperature and RPM. Same plant, same load worlds, same seeds.
import sys, os, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dcr'); sys.path.insert(0, D)
import dcr_body as Q
seed, lo, hi = 136_000_000, 60, 80
def run(s, salt, policy, steps=300):
    T, r, base, inr, forced = 70, 1, 5, [], 0
    for t in range(steps):
        u = Q.rng32(seed, s, t, salt)
        if u % 100 == 0: base = 2 + (u >> 8) % 7
        elif u % 20 == 1: base = min(7, max(3, base + (1 if (u >> 8) & 1 else -1)))
        L = base + (u >> 12) % 3 - 1; rn = (max(0, r - 1), min(3, r + 1)); ok = [lo <= T + L - (2 + 2 * rn[a]) <= hi for a in (0, 1)]
        forced += ok[0] == ok[1] and not ok[0]
        a = policy(T, r, ok); r = rn[a]; T = T + L - (2 + 2 * r); inr.append(lo <= T <= hi)
        if T < lo - 20 or T > hi + 20: T = 70
    return np.mean(inr), forced
P = {'oracle': lambda T, r, ok: 0 if ok[0] else 1, 'temp_rule': lambda T, r, ok: 1 if T > 70 else 0,
     'temp_rpm_rule': lambda T, r, ok: 1 if (T > 70 or (T > 66 and r <= 1)) else 0}
for name, pol in P.items():
    x = [run(s, salt, pol) for s in range(32) for salt in (9_300_000, 9_400_000)]
    print(f'{name:14s} in-range {np.mean([a for a, b in x]):.3f}  both-unsafe steps/300 {np.mean([b for a, b in x]):.1f}')
