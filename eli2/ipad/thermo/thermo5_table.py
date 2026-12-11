# THERMAL stage 5 = CEILING CHECK for the learning law (chat 14 GO 12-11, Mac c0). No body: an ideal table learner with ELI's senses.
# State = (temp ctx hot>70, RPM band r>=2) -> 4 states; one integer weight per (state, action), init 4, bounds 0..8; act = argmax, ties by rng.
# The consequence is the same as stage 2: E1 iff the chosen action's real T' leaves [60,80] (forced erase if both leave, forced preserve if
# neither does). Laws:  DEP: on E1, chosen weight -1 (ELI's route (a): depress-only, erase-only).
#   DEP_OTHER: also +1 to the unchosen action on E1 (2 actions: no hidden teacher).  DEP_PRES: also +1 to the chosen action on a preserve.
#   DEP_BOTH: both.  Rows *_ctx use the temp ctx only (2 states).
# Phases as stage 2: TRAIN 1000 on world A, then frozen 300 on new world B, then frozen 300 on world C (no idle needed: a table does not decay).
# PASS (pre-registered): frozen in-range >= .90 on B and C. Seeds 139M, S=32. Plant ceiling: temp_rule .992 (stage 2).
import sys, os, json, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dcr'); sys.path.insert(0, D)
import dcr_body as Q
seed, lo, hi, S = 139_000_000, 60, 80, 32
LAWS = {'DEP': (0, 0), 'DEP_OTHER': (1, 0), 'DEP_PRES': (0, 1), 'DEP_BOTH': (1, 1)}


def life(s, law, rpm):
    oth, pres = LAWS[law]; W = np.full((4, 2), 4, np.int64); R = {}
    def world(tag, salt, steps, learn):
        T, r, base, inr, e1 = 70, 1, 5, [], 0
        for t in range(steps):
            u = Q.rng32(seed, s, t, salt)
            if u % 100 == 0: base = 2 + (u >> 8) % 7
            elif u % 20 == 1: base = min(7, max(3, base + (1 if (u >> 8) & 1 else -1)))
            L = base + (u >> 12) % 3 - 1; st = 2 * (T > 70) + ((r >= 2) if rpm else 0)
            rn = (max(0, r - 1), min(3, r + 1)); ok = [lo <= T + L - (2 + 2 * rn[a]) <= hi for a in (0, 1)]
            a = int(np.argmax(W[st])) if W[st, 0] != W[st, 1] else int(Q.rng32(seed, s, t, salt + 7) & 1)
            e = not ok[a]; e1 += e
            if learn:
                if e:
                    W[st, a] = max(0, W[st, a] - 1)
                    if oth: W[st, 1 - a] = min(8, W[st, 1 - a] + 1)
                elif pres: W[st, a] = min(8, W[st, a] + 1)
            r = rn[a]; T = T + L - (2 + 2 * r); inr.append(lo <= T <= hi)
            if T < lo - 20 or T > hi + 20: T = 70
        R[tag] = float(np.mean(inr[-200:] if learn else inr)); R[tag + '_E1'] = e1
    world('train', 9_200_000, 1000, 1); world('testB', 9_300_000, 300, 0); world('testC', 9_400_000, 300, 0)
    return R


if __name__ == '__main__':
    out = {}
    for rpm in (1, 0):
        for law in LAWS:
            name = law + ('' if rpm else '_ctx'); x = [life(s, law, rpm) for s in range(S)]; out[name] = x
            f = lambda k: np.asarray([v[k] for v in x]); sem = lambda k: f(k).std(ddof=1) / np.sqrt(S)
            ok = f('testB').mean() >= .9 and f('testC').mean() >= .9
            print(f"{name:14s} train {f('train').mean():.3f} (E1 {f('train_E1').mean():5.1f}) | frozen B {f('testB').mean():.3f}±{sem('testB'):.3f}"
                  f" | C {f('testC').mean():.3f}±{sem('testC'):.3f}  {'PASS' if ok else 'FAIL'}", flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'thermo5_result.json'), 'w'))
