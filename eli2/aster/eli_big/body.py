# ELI BIG body (chat 14, 12-11; Brian: "human level sized eli on aster1 ... baby room ... all english words").
# GPU tissue body = the HYBRID P0/P1t law (c0 p1t2_run.run) scaled up, vectorised in torch. Nothing here reads a score.
#  Sense organ (frozen, inherited): word -> L lines (MiniLM -> random projection, top-KON on). Input = [current lines,
#  short trace (H2: decay .707, order-2 context), long trace (decay LT, association/topic)] = 3L input lines.
#  K cells, each with FAN random input claws (fixed wiring); kWTA: the KW most driven cells are active (local inhibition).
#  Contacts cell k -> line l: w (int16), store (int8), returns (uint8), flags (bit0 live, bit1 stable). Readout sees LIVE contacts.
#  Prediction: line l "expects" if active live drive > half of max. The next word ARRIVES on the same lines (physical input):
#  expected-absent = erase on that line (depress its active contacts, route a); present-unexpected = potentiate (other).
#  Tissue laws (v1_003/L7 + c0 P1t2 pool rule): a line that fired returns a finite pool POOLPC*KW split over its active live
#  contacts (store cap 64, returns++); erase costs COIN. Every UPK steps: unstable store -1, die at 0, stabilise at NRET returns,
#  sprout NSPR dead sites (w0 low). Every SUPK steps: stable store -1 (unused stable contacts die; use refills). Births: all live.
import torch, math
dev = 'cuda'
class Body:
    def __init__(s, L=1024, K=1_000_000, KW=1024, FAN=6, seed=0, POOLPC=4, COIN=2, UPK=1024, SUPK=256, NRET=10, CAP=64, STO0=8, LT=0.9):
        g = torch.Generator(device=dev).manual_seed(seed); s.g = g
        s.L, s.K, s.KW, s.FAN = L, K, KW, FAN; s.POOL = POOLPC * KW; s.COIN, s.UPK, s.SUPK, s.NRET, s.CAP, s.STO0, s.LT = COIN, UPK, SUPK, NRET, CAP, STO0, LT
        s.fi = torch.randint(0, 3 * L, (K, FAN), device=dev, generator=g, dtype=torch.int32)
        s.fw = (0.5 + 0.5 * torch.rand((K, FAN), device=dev, generator=g)).half()
        s.w = torch.randint(13107, 19661, (L, K), device=dev, generator=g, dtype=torch.int16)       # 0.4..0.6 of 32767
        s.sto = torch.full((L, K), STO0, device=dev, dtype=torch.int8)
        s.ret = torch.zeros((L, K), device=dev, dtype=torch.uint8)
        s.F = torch.ones((L, K), device=dev, dtype=torch.uint8)                                        # START = 1: overproduction
        s.x = torch.zeros(3 * L, device=dev); s.tr = torch.zeros(L, device=dev); s.lt = torch.zeros(L, device=dev)
        s.ep = 0; s.hb = 0; s.inj = 0; s.nspr = max(1, round(6 * L * K / 1200))
        s.stats = dict(sprouts=0, prunes=0, erases=0, steps=0)
    def hear(s, lines):                      # lines: bool L (the word arriving on the sense organ)
        x = lines.float(); L = s.L
        s.tr = s.tr * 0.70711 + x; s.lt = s.lt * s.LT + x
        s.x[:L] = x; s.x[L:2 * L] = s.tr - x; s.x[2 * L:] = s.lt - x
        u = (s.x[s.fi].half() * s.fw).float().sum(1)
        s.act = torch.topk(u, s.KW).indices
        s.wa = s.w[:, s.act]; s.la = (s.F[:, s.act] & 1).bool()
        s.d = (s.wa.float() * s.la).sum(1)                                     # live drive per line
        return s.d / (s.KW * 32767.0)                                          # expectation per line (0..1)
    def learn(s, nxt):                       # nxt: bool L, the next word arriving; local compare on each line
        pr = (2 * s.d > s.KW * 32767.0); ob = nxt
        sg = torch.zeros(s.L, device=dev, dtype=torch.int32)
        sg[pr & ~ob] = -1; sg[~pr & ob] = 1                                     # erase (route a) / other
        wa = (s.wa.int() + (sg[:, None] * 2048) * s.la).clamp(0, 32767).short()
        s.w[:, s.act] = wa
        er = pr & ~ob; nfire = int(pr.sum()); nerr = int(er.sum()); s.stats['erases'] += nerr
        if nfire:                                                               # L3 trophic return on fired lines (finite pool)
            nel = s.la.sum(1).clamp(min=1); gain = (s.POOL // nel).clamp(max=127)
            st = s.sto[:, s.act].int() + (gain[:, None] * s.la * pr[:, None]) - (s.COIN * s.la * er[:, None])
            s.sto[:, s.act] = st.clamp(0, s.CAP).to(torch.int8)
            rt = s.ret[:, s.act].int() + (s.la * pr[:, None]).int()
            s.ret[:, s.act] = rt.clamp(max=255).to(torch.uint8)
        s.hb = ((s.hb << 1) | (1 if nfire and nerr * 2 > nfire else 0)) & 1023
        if bin(s.hb).count('1') >= 3 and (s.hb & 1): s.inj = 20
        s.ep += 1; s.stats['steps'] += 1
        if s.ep % s.SUPK == 0: s.turnover(stable=True)
        if s.ep % s.UPK == 0: s.turnover(stable=False); s.sprout()
        if s.inj > 0: s.inj -= 1
    @torch.no_grad()
    def turnover(s, stable):                 # chunked over cells (VRAM): L2/L4/L5 or L7
        C = 65536
        for a in range(0, s.K, C):
            F = s.F[:, a:a + C]; sto = s.sto[:, a:a + C]; ret = s.ret[:, a:a + C]
            live = (F & 1).bool(); stb = (F & 2).bool()
            sel = live & stb if stable else live & ~stb
            sto -= sel.to(torch.int8)
            die = sel & (sto <= 0)
            s.stats['prunes'] += int(die.sum())
            F[die] = 0; sto[die] = 0; ret[die] = 0
            if not stable:
                mk = live & ~stb & ~die & (ret >= s.NRET); F[mk] = 3
    @torch.no_grad()
    def sprout(s):
        n = s.nspr * (4 if s.inj > 0 else 1)
        ix = torch.randint(0, s.L * s.K, (n,), device=dev, generator=s.g)
        Ff = s.F.view(-1); dead = Ff[ix] == 0; ix = ix[dead]
        Ff[ix] = 1; s.sto.view(-1)[ix] = s.STO0; s.ret.view(-1)[ix] = 0; s.w.view(-1)[ix] = 617
        s.stats['sprouts'] += int(ix.numel())
    def census(s):
        live = stab = 0; C = 65536
        for a in range(0, s.K, C):
            F = s.F[:, a:a + C]; live += int((F & 1).sum()); stab += int(((F & 3) == 3).sum())
        return live, stab
    def state(s): return dict(fi=s.fi, fw=s.fw, w=s.w, sto=s.sto, ret=s.ret, F=s.F, x=s.x, tr=s.tr, lt=s.lt,
                              meta=torch.tensor([s.ep, s.hb, s.inj]), **{f'st_{k}': torch.tensor(v) for k, v in s.stats.items()})
    def load(s, d):
        for k in ('fi', 'fw', 'w', 'sto', 'ret', 'F', 'x', 'tr', 'lt'): getattr(s, k).copy_(d[k])
        s.ep, s.hb, s.inj = [int(v) for v in d['meta']]
        for k in s.stats: s.stats[k] = int(d[f'st_{k}'])
