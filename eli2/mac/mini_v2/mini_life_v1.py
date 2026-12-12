# MINI ELI v2 (Mac 12-12, chat 14 task): small-scale test of ELI BIG's design before changing BIG on Aster.
# Same world as BIG: TinyStories library (first 300 MB) read word by word, the PARENT's lessons every PEVERY-th line (common words first,
# REPLAY spaced repetition), BIG's frozen word organ (organ.npz: 84,919 words -> 1024 lines, 64 on; SAY words).
# Arms (env ARM):
#   v0       = BIG's law: one kWTA over [current, short trace (unnormalised, decay .707), long trace (decay .9)] (3L inputs, FAN claws),
#              prediction per LINE (expects if drive > half), local surprise: expected-absent depress, present-unexpected potentiate.
#   v2       = three pools of cells, each with its own kWTA: current-word cells, short-trace cells (normalised, past words only),
#              long-trace cells (normalised association trace, decay .9). Readout = graded WORD CELLS (one per SAY word) fed by all active
#              cells; local graded law: each word cell compares its own drive with its own word's arrival (dw = ETA*(arrived - drive)).
#   v2nolong = v2 without the long-trace pool.
# Tissue laws are OFF in all arms (first pass, honest simplification). Measurement only (never fed back): story next-word rank among SAY
# words (every 8th step), and the concept probes (probes.json: 'seen' = taught by a lesson already reached, 'unseen' = never taught).
import os, sys, re, gzip, json, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); BIG = os.path.join(HERE, '..', 'ai_01_push', 'eli2', 'aster', 'eli_big')
ARM = os.environ.get('ARM', 'v2'); K = int(os.environ.get('K', 48000)); KW = int(os.environ.get('KW', 96)); FAN = 6
STEPS = int(os.environ.get('STEPS', 1_000_000)); LOGS = int(os.environ.get('LOGS', 20000)); PROBE_EVERY = int(os.environ.get('PROBE_EVERY', 100000))
PEVERY = int(os.environ.get('PEVERY', 2)); REPLAY = float(os.environ.get('REPLAY', 0.5)); ETA = float(os.environ.get('ETA', 1 / 16)); SEED = int(os.environ.get('SEED', 0))
LD = sys.argv[1]; os.makedirs(LD, exist_ok=True); torch.set_num_threads(int(os.environ.get('NT', 3))); torch.manual_seed(SEED)
TOK = re.compile(r"[a-z']+|[.!?]")
def tokens(text): return ['.' if t in '.!?' else t for t in TOK.findall(text.lower().replace('<|endoftext|>', ' . '))]
Z = np.load(os.path.join(BIG, 'organ.npz')); WORDS = list(Z['words']); IX = {w: i for i, w in enumerate(WORDS)}
ON = torch.tensor(Z['on'].astype(np.int64)); SAY = torch.tensor(Z['say'].astype(np.int64)); L = 1024; NS = len(SAY)
SAYPOS = {int(v): i for i, v in enumerate(Z['say'])}
CS = torch.zeros((NS, L)); CS[torch.arange(NS)[:, None], ON[SAY]] = 1
def lines(i): v = torch.zeros(L); v[ON[i]] = 1.0; return v

class V0:                                   # BIG's body law (no tissue)
    def __init__(s):
        g = torch.Generator().manual_seed(SEED); s.fi = torch.randint(0, 3 * L, (K, FAN), generator=g); s.fw = 0.5 + 0.5 * torch.rand((K, FAN), generator=g)
        s.w = 0.4 + 0.2 * torch.rand((L, K), generator=g); s.reset()
    def reset(s): s.tr = torch.zeros(L); s.lt = torch.zeros(L)
    def hear(s, x):
        s.tr = s.tr * 0.70711 + x; s.lt = s.lt * 0.9 + x
        xx = torch.cat([x, s.tr - x, s.lt - x]); u = (xx[s.fi] * s.fw).sum(1)
        s.act = torch.topk(u, KW).indices; s.d = s.w[:, s.act].sum(1); return s.d / KW
    def learn(s, nxt, nxt_say):
        pr = s.d > KW / 2; ob = nxt > 0; sg = torch.zeros(L); sg[pr & ~ob] = -1; sg[~pr & ob] = 1
        s.w[:, s.act] = (s.w[:, s.act] + sg[:, None] * 0.0625).clamp(0, 1)
    def scores(s, p):                       # per-word log-likelihood from independent line expectations (BIG's decode)
        p = p.clamp(.02, .98); return CS @ (torch.log(p) - torch.log1p(-p))

class V2:
    def __init__(s, pools):
        g = torch.Generator().manual_seed(SEED); s.pools = pools; s.kp = K // 3; s.kwp = KW // 3
        s.fi = [torch.randint(0, L, (s.kp, FAN), generator=g) for _ in pools]; s.fw = [0.5 + 0.5 * torch.rand((s.kp, FAN), generator=g) for _ in pools]
        s.wv = 0.4 + 0.2 * torch.rand((NS, s.kp * len(pools)), generator=g)   # word cells <- all pool cells
        s.n = s.kwp * len(pools); s.reset()
    def reset(s): s.tr = torch.zeros(L); s.lt = torch.zeros(L)
    def hear(s, x):
        src = {'cur': x, 'short': s.tr, 'long': s.lt}; acts = []
        for j, nm in enumerate(s.pools):
            u = (src[nm][s.fi[j]] * s.fw[j]).sum(1); acts.append(torch.topk(u, s.kwp).indices + j * s.kp)
        s.tr = s.tr * 0.70711 + 0.29289 * x; s.lt = s.lt * 0.9 + 0.1 * x          # normalised traces (past words only at next step)
        s.act = torch.cat(acts); s.D = s.wv[:, s.act]; return s.D.sum(1) / s.n
    def learn(s, nxt, nxt_say):
        t = torch.zeros(NS)
        if nxt_say >= 0: t[nxt_say] = 1.0
        p = s.D.sum(1) / s.n; s.wv[:, s.act] = (s.D + ETA * (t - p)[:, None]).clamp(0, 1)
    def scores(s, p): return p

B = V0() if ARM == 'v0' else V2(['cur', 'short', 'long'] if ARM == 'v2' else ['cur', 'short'])
def rank(p, tgt): sc = B.scores(p); return int((sc > sc[SAYPOS[tgt]]).sum())
LES = gzip.open(os.path.join(BIG, 'lessons.txt.gz'), 'rt').read().split('\n'); PROBES = json.load(open(os.path.join(BIG, 'probes.json')))
lno = 0
def probe():
    keep = (B.tr.clone(), B.lt.clone()); res = {}
    for nm, items in PROBES.items():
        h1 = h5 = n = 0
        for pr, tg, li in items:
            if nm == 'seen' and li >= lno: continue
            ws = [IX[t] for t in tokens(pr) if t in IX]
            if not ws or tg not in IX or IX[tg] not in SAYPOS: continue
            B.reset()
            for w in ws: p = B.hear(lines(w))
            rk = rank(p, IX[tg]); h1 += rk == 0; h5 += rk < 5; n += 1
        res[nm + '_top1'] = round(h1 / max(n, 1), 3); res[nm + '_top5'] = round(h5 / max(n, 1), 3); res[nm + '_n'] = n
    B.tr, B.lt = keep; return res
f = open(os.path.join(HERE, 'lib', 'TinyStories-train-head.txt'), 'rb'); RNG = np.random.default_rng(SEED)
log = open(os.path.join(LD, 'life.jsonl'), 'w'); T0 = time.time(); step = 0; nline = 0; prev = None; r1 = r5 = rn = 0
while step < STEPS:
    nline += 1
    if PEVERY and nline % PEVERY == 0:
        if lno > 0 and RNG.random() < REPLAY: raw = LES[int(lno * RNG.random() ** 2)]
        else: raw = LES[lno % len(LES)]; lno += 1
    else:
        raw = f.readline().decode('utf8', 'ignore')
        if not raw: f.seek(0); continue
    for w in [IX[t] for t in tokens(raw) if t in IX]:
        if prev is not None:
            p = B.hear(lines(prev))
            if step % 8 == 0 and w in SAYPOS: rk = rank(p, w); r1 += rk == 0; r5 += rk < 5; rn += 1
            B.learn(lines(w), SAYPOS.get(w, -1)); step += 1
            if step % LOGS == 0:
                rec = dict(step=step, lessons=lno, acc1=round(r1 / max(rn, 1), 4), acc5=round(r5 / max(rn, 1), 4), sec=round(time.time() - T0, 1))
                if step % PROBE_EVERY == 0: rec.update(probe())
                log.write(json.dumps(rec) + '\n'); log.flush(); print(ARM, json.dumps(rec), flush=True); r1 = r5 = rn = 0
        prev = w
log.write(json.dumps(dict(stopped=step)) + '\n')
