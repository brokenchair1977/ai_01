# ELI2 E0, third port (iPad session, cloud x86, 12-10). Pure numpy, no numba, no torch.
# Written from eli2_kernel_spec.md v0.3. The tick kernel is vectorized over all KMAX cells/contacts (no per-cell loop),
# a different code shape from the two numba ports, so a shared hash is a real check of the spec.
# World details the spec leaves out (trial timing, windows, hash layout) follow eli2_body.py and are listed in SPEC_GAPS.md.
# Usage: python eli2_body_np.py hash   -> must print 2f40f71c273b0aa7460efec52b6e686c3e6ae5e30e33a69e9cf3bf4d445c6bb5
#        python eli2_body_np.py trace  -> per-trial sha256 list (state after each trial), for the regression harness
import sys, os, hashlib
import numpy as np

KMAX, TILE = 600, 10
U64 = np.uint64
C1, C2, C3 = U64(0x9E3779B97F4A7C15), U64(0xBF58476D1CE4E5B9), U64(0x94D049BB133111EB)


def rng32(seed, tile, tick, i):
    """splitmix64(seed ^ tile<<48 ^ tick<<20 ^ i), top 32 bits, as int64. i may be an array."""
    i = np.atleast_1d(np.asarray(i, dtype=np.uint64))
    base = U64(seed) ^ (U64(tile) << U64(48)) ^ (U64(tick) << U64(20))
    with np.errstate(over='ignore'):
        z = (i ^ base) + C1
        z = (z ^ (z >> U64(30))) * C2
        z = (z ^ (z >> U64(27))) * C3
        z = z ^ (z >> U64(31))
    return (z >> U64(32)).astype(np.int64)


def r1(seed, tile, tick, i):
    return int(rng32(seed, tile, tick, i)[0])


def mulR16(a, b):
    """(a*b + 2^15) >> 16, int64, arithmetic shift (works on python ints and int64 arrays)."""
    return (np.asarray(a, np.int64) * np.asarray(b, np.int64) + 32768) >> 16


class Genome:
    NAMES = ['av', 'aa', 'ba', 'ax', 'ay', 'ac', 'ae', 'wus', 'w0', 'bsl',
             'K', 'fan', 'finh', 'thr', 'ginh', 'akc', 'hk', 'gapl', 'gpl', 'ap', 'kih', 'gti', 'eta']

    def __init__(self, path):
        z = np.load(path)
        for n, v in zip(self.NAMES, z['G'].tolist()):
            setattr(self, n, int(v))
        self.TH = [int(t) for t in z['TH']]
        self.PH = [int(t) for t in z['PH']]
        self.LUT = z['LUT'].astype(np.int64)

    def sha(self, path):
        z = np.load(path)
        return hashlib.sha256(z['G'].tobytes() + z['TH'].tobytes() + z['PH'].tobytes() + z['LUT'].tobytes()).hexdigest()


class World:
    """One body in one world s (tile = s). All state i32-range Q16 held in int64 arrays."""

    def __init__(self, g, seed, s, N=25, epoch=0):
        self.g, self.seed, self.s, self.N = g, seed, s, N
        n = np.arange(N)
        # line roles: stable sort of keys; ranks 0..9 = A, 10..19 = B, 20.. = decoy
        order = np.argsort(rng32(seed, s, 0, 2_000_000 + epoch * 1000 + n), kind='stable')
        rank = np.empty(N, np.int64); rank[order] = n
        self.A, self.B, self.D = rank < 10, (rank >= 10) & (rank < 20), rank >= 20
        # claws: per cell, rank lines by key; first fan excitatory (+1.0), next finh inhibitory (-ginh)
        kk = np.arange(KMAX)[:, None] * N + n[None, :]
        ck = rng32(seed, s, 0, 5_000_000 + kk.ravel()).reshape(KMAX, N)
        cr = np.argsort(np.argsort(ck, axis=1, kind='stable'), axis=1, kind='stable')
        self.Wc = np.where(cr < g.fan, 65536, np.where(cr < g.fan + g.finh, -g.ginh, 0)).astype(np.int64)
        # output weights
        self.w = mulR16(g.w0, 32768 + (rng32(seed, s, 0, 4_000_000 + np.arange(KMAX)) >> 16))
        z = lambda: np.zeros(KMAX, np.int64)
        self.v, self.dth, self.h, self.spl, self.xbar, self.e = z(), z(), z(), z(), z(), z()
        self.vo = self.ao = self.ybar = self.c = self.apl = 0
        self.tick = 0                       # birth = tick 0
        self.events = self.touched = 0
        self.alive = np.arange(KMAX) < g.K
        self.kidx = np.arange(KMAX)

    def state_bytes(self):
        a = np.array([self.vo, self.ao, self.ybar, self.c, self.apl, self.tick], np.int64)
        return b''.join(x.tobytes() for x in (self.v, self.dth, self.h, self.spl, self.xbar, self.e, self.w, a))

    def trial(self, cue_q32, bg_q32, gap=0, decoy=0, burst=0, T_fixed=0, plast=1):
        g, seed, s, N = self.g, self.seed, self.s, self.N
        TH, PH = g.TH, g.PH
        us = 20 + gap if gap > 0 else 15
        T = T_fixed if T_fixed > 0 else us + 20
        self.tick += 1
        ty = r1(seed, s, self.tick, 3_000_000) % 3
        don = bool(decoy) and r1(seed, s, self.tick, 3_000_001) < 2 ** 31
        bon = bool(burst) and r1(seed, s, self.tick, 3_000_002) < 2 ** 31
        b0 = r1(seed, s, self.tick, 3_000_003) % max(us - 10, 1)
        neg = s % 2 == 0
        rew = (ty < 2) == neg
        cue_mask = self.A if ty == 0 else (self.B if ty == 1 else (self.A | self.B))
        lines = np.arange(N)
        resp = 0
        for t in range(T):
            if t > 0:
                self.tick += 1
            # 1. input (rates summed in Q32)
            rate = np.full(N, bg_q32, np.int64)
            if t < 20: rate += cue_q32 * cue_mask
            if don and 20 <= t < 30: rate += 1288490189 * self.D
            if bon and b0 <= t < b0 + 10: rate += 987842478
            x = (rng32(seed, s, self.tick, lines) < rate).astype(np.int64)
            self.events += int(x.sum())
            food = 65536 if (rew and us <= t < us + 8) else 0
            # 2. layer drive
            u = self.Wc @ x
            self.touched += KMAX * N
            # 3-4. pools from last tick's spikes
            self.apl = int(mulR16(32768, self.apl)) + (int(self.spl.sum()) << 16) // g.K
            ti = (self.spl.reshape(-1, TILE).sum(1) << 16) // TILE
            tk = np.repeat(ti, TILE)
            # 5. layer cells (all at once; they only read last-tick pools)
            v = mulR16(g.akc, self.v) + u - int(mulR16(g.gapl, self.apl)) + mulR16(g.thr, mulR16(g.gpl, self.h) - mulR16(g.gti, tk))
            sp = ((v > g.thr + self.dth) & self.alive).astype(np.int64)
            self.v = np.where(sp == 1, 0, v)
            self.h = np.clip(mulR16(g.ap, self.h) + 65536 * sp - mulR16(g.kih, self.apl + tk), 0, 65536)
            self.dth = np.clip(self.dth + mulR16(g.hk, sp * 65536 - 2621), -int(mulR16(58982, g.thr)), 20 * 65536)
            self.events += int(sp.sum())
            # 6. output cell
            uo = int((sp * self.w).sum())
            idx = uo >> 8
            fo = int(g.LUT[idx]) if idx <= 16383 else int(g.LUT[16383]) + int(mulR16(g.bsl, uo - (16383 << 8)))
            self.vo = int(mulR16(g.av, self.vo)) + fo + int(mulR16(g.wus, food))
            spo = 1 if self.vo > 65536 + self.ao else 0
            if spo: self.vo = 0
            self.ao = int(mulR16(g.aa, self.ao)) + int(mulR16(g.ba, spo * 65536))
            self.events += spo
            if t < us: resp += spo
            # 7. traces + learning (dense over all KMAX contacts)
            so = 65536 * spo
            self.ybar = int(mulR16(g.ay, self.ybar)) + so
            self.c = int(mulR16(g.ac, self.c)) + (65536 - g.ac) * spo
            yb, c = self.ybar, self.c
            xk = 65536 * sp
            xb = mulR16(g.ax, self.xbar) + xk
            self.xbar = xb
            e = (mulR16(g.ae, self.e) + mulR16(PH[0], mulR16(xb, so)) + mulR16(PH[1], mulR16(xk, yb))
                 + mulR16(PH[2], mulR16(xb, yb)) + mulR16(PH[3], xk))
            e = np.clip(e, -655360, 655360)
            self.e = e
            if plast:
                w = self.w
                xbc = mulR16(xb, c)
                dw = (mulR16(TH[0], mulR16(xb, so)) + mulR16(TH[1], mulR16(xk, yb)) + mulR16(TH[2], mulR16(xb, yb))
                      + mulR16(TH[3], xk) + mulR16(TH[4], xb) + int(mulR16(TH[5], so)) + int(mulR16(TH[6], yb))
                      + mulR16(TH[7], w) + mulR16(TH[8], xbc) + mulR16(TH[9], mulR16(xbc, c))
                      + mulR16(TH[10], mulR16(food, e)) + mulR16(TH[11], mulR16(food, xb))
                      + int(mulR16(TH[12], mulR16(food, yb))) + int(mulR16(TH[13], food))
                      + mulR16(TH[14], mulR16(food, w)) + mulR16(TH[15], e))
                prod = g.eta * dw
                dlt = (prod >> 32) + ((prod & 0xFFFFFFFF) > rng32(seed, s, self.tick, 1_000_000 + self.kidx))
                self.w = np.clip(w + dlt, 0, 65536)
            self.touched += KMAX
            self.spl = sp
        return resp, ty


def life(g, seed, s, ntr, N=25, cue=.3, bg=.02, trace=False, **kw):
    q = lambda r: int(round(r * 2 ** 32))
    W = World(g, seed, s, N)
    R, Y, H = [], [], []
    for _ in range(ntr):
        r, y = W.trial(q(cue), q(bg), **kw)
        R.append(r); Y.append(y)
        if trace: H.append(hashlib.sha256(W.state_bytes()).hexdigest())
    return np.array(R, np.int64), np.array(Y, np.int64), W, H


E0_HASH = '2f40f71c273b0aa7460efec52b6e686c3e6ae5e30e33a69e9cf3bf4d445c6bb5'

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    g = Genome(os.path.join(here, '..', 'genome.npz'))
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'hash'
    if cmd == 'hash':
        r, y, W, _ = life(g, 1, 1, 10)
        hx = hashlib.sha256(r.tobytes() + y.tobytes() + W.w.tobytes()).hexdigest()
        print(hx, 'MATCH' if hx == E0_HASH else 'MISMATCH')
    elif cmd == 'trace':
        _, _, _, H = life(g, 1, 1, 10, trace=True)
        print('\n'.join(H))
