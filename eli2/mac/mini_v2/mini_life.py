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
# Round 2 (chat 14, 12-12) adds:
#   bigram   = CONTROL count table: last word -> next SAY word counts (oracle, not a body).
#   bag      = CONTROL count table: decayed bag of the last 8 words (decay BAGD) -> next SAY word; score = sum_w h[w] * P(next | w).
#   prefix   = CONTROL count table keyed by the whole sentence so far (all words since the last '.'): a lookup ceiling for the probes.
#   v2mix    = v2 with a third pool of CONJUNCTIVE cells: half of each cell's claws read the current word, half the short trace
#              (pools cur | short | mix). Count controls showed facts need subject x position, which separate pools cannot form.
#   env GAIN = lesson-gated plasticity: on lesson lines the word-cell rate is ETA*GAIN (a body-side DA/MOD-like gain).
#   env SLOW = separate slow store (second word-cell matrix, starts 0), written ONLY on lesson lines (rate ETA*SLOW), read added to the fast one.
#   env SLEEP= every SLEEP steps replay SLEEPN random already-taught lesson lines through the slow store only (not counted as steps/measured).
#   env PEVERY=1 = lessons only (no stories).
# BRAIN-EVOLUTION LADDER (chat 14 / Brian 12-12: "a structure issue... look at brain evolution"). Input z = [current word lines,
# normalised short trace of past words] (2L). All stores are graded word cells (dw = rate*(arrived - own drive)).
#   mb  (L2 insect mushroom body): ONE big Kenyon layer (K cells, FAN claws each drawn at random from BOTH halves of z), APL-like
#       global inhibition = kWTA keeping KW active (sweep KW: sparsity). Output contacts DA-gated: rate = ETA * DA, DA = GAIN on lesson lines.
#   hip (L3): DG = sparse Kenyon-like separator (KDG, KWDG) -> CA3 (K3 cells, claws on DG, + Hebbian recurrent completion, one pass)
#       -> FAST word cells written only on lesson lines (rate ETAF). SLOW word cells on the DG code: online at ETA on every line
#       (interleaved) + sleep replay of taught lesson lines (SLEEP/SLEEPN). Readout = fast + slow.
#   cls (L4, complementary learning systems): as hip, but the SLOW store reads a separate dense CORTEX layer (KC cells, KWC active,
#       overlapping codes) - the slow interleaved learner where transfer should come from.
#   env QUIZ = PRESSURE: every QUIZ steps the body is quizzed QN times on probe-type prompts from lessons already taught (never a probe
#       fact). It answers its top word; DA = 1 if right -> potentiate that answer's active contacts; no reward -> depress them (the cost).
#       The right word is never shown in a quiz (reward only). Replay of lesson TEXT in sleep is a stand-in for hippocampal reactivation.
# Tissue laws are OFF in all arms (first pass, honest simplification). Measurement only (never fed back): story next-word rank among SAY
# words (every 8th step), and the concept probes (probes.json: 'seen' = taught by a lesson already reached, 'unseen' = never taught).
import os, sys, re, gzip, json, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); BIG = os.environ.get('BIG') or next((p for p in (os.path.join(HERE, '..', 'ai_01_push', 'eli2', 'aster', 'eli_big'),     # Mac layout
       os.path.join(HERE, '..', '..', 'aster', 'eli_big')) if os.path.exists(p)), None)                                           # repo layout
LIB = os.environ.get('LIB', os.path.join(HERE, 'lib', 'TinyStories-train-head.txt'))  # first 300 MB of TinyStories train
ARM = os.environ.get('ARM', 'v2'); K = int(os.environ.get('K', 48000)); KW = int(os.environ.get('KW', 96)); FAN = 6
STEPS = int(os.environ.get('STEPS', 1_000_000)); LOGS = int(os.environ.get('LOGS', 20000)); PROBE_EVERY = int(os.environ.get('PROBE_EVERY', 100000))
PEVERY = int(os.environ.get('PEVERY', 2)); REPLAY = float(os.environ.get('REPLAY', 0.5)); ETA = float(os.environ.get('ETA', 1 / 16)); GAIN = float(os.environ.get('GAIN', 1)); SLOW = float(os.environ.get('SLOW', 0))
SLEEP = int(os.environ.get('SLEEP', 0)); SLEEPN = int(os.environ.get('SLEEPN', 200)); BAGD = float(os.environ.get('BAGD', 0.7)); SEED = int(os.environ.get('SEED', 0))
QUIZ = int(os.environ.get('QUIZ', 0)); QN = int(os.environ.get('QN', 20)); QG = float(os.environ.get('QG', 1)); ETAF = float(os.environ.get('ETAF', 0.5))
KDG = int(os.environ.get('KDG', 48000)); KWDG = int(os.environ.get('KWDG', 48)); K3 = int(os.environ.get('K3', 8000)); KW3 = int(os.environ.get('KW3', 80))
KC = int(os.environ.get('KC', 48000)); KWC = int(os.environ.get('KWC', 1536)); BETA = float(os.environ.get('BETA', 0.5)); FANE = int(os.environ.get('FANE', 6))
LD = sys.argv[1]; os.makedirs(LD, exist_ok=True); torch.set_num_threads(int(os.environ.get('NT', 3))); torch.manual_seed(SEED)
TOK = re.compile(r"[a-z']+|[.!?]")
def tokens(text): return ['.' if t in '.!?' else t for t in TOK.findall(text.lower().replace('<|endoftext|>', ' . '))]
Z = np.load(os.path.join(BIG, 'organ.npz')); WORDS = list(Z['words']); IX = {w: i for i, w in enumerate(WORDS)}
ON = torch.tensor(Z['on'].astype(np.int64)); SAY = torch.tensor(Z['say'].astype(np.int64)); L = 1024; NS = len(SAY)
SAYPOS = {int(v): i for i, v in enumerate(Z['say'])}
CS = torch.zeros((NS, L)); CS[torch.arange(NS)[:, None], ON[SAY]] = 1
def lines(i): v = torch.zeros(L); v[ON[i]] = 1.0; return v

class Expand:                               # Kenyon-like expansion: random claws on BOTH halves of z, kWTA (APL-like global inhibition)
    def __init__(s, k, kw, g):
        s.k, s.kw = k, kw; s.fi = torch.randint(0, 2 * L, (k, FANE), generator=g); s.fw = 0.5 + 0.5 * torch.rand((k, FANE), generator=g)
    def __call__(s, z): return torch.topk((z[s.fi] * s.fw).sum(1), s.kw).indices
class WordCells:                            # graded word cells over a cell population
    def __init__(s, k, g, zero=False): s.w = torch.zeros((NS, k)) if zero else 0.4 + 0.2 * torch.rand((NS, k), generator=g)
    def read(s, act): s.act = act; s.D = s.w[:, act]; return s.D.sum(1) / len(act)
    def learn(s, t, rate): p = s.D.sum(1) / len(s.act); s.w[:, s.act] = (s.D + rate * (t - p)[:, None]).clamp(0, 1)
    def reinforce(s, a, da, rate):          # reward-only: no target shown
        d = s.w[a, s.act]; s.w[a, s.act] = (d + rate * ((1 - d) if da else -d)).clamp(0, 1)
def onehot(nxt_say):
    t = torch.zeros(NS)
    if nxt_say >= 0: t[nxt_say] = 1.0
    return t
class MB:                                   # L2 mushroom body
    def __init__(s):
        g = torch.Generator().manual_seed(SEED); s.kc = Expand(K, KW, g); s.out = WordCells(K, g); s.reset()
    def reset(s): s.tr = torch.zeros(L); s.lt = torch.zeros(L)
    def hear(s, x):
        z = torch.cat([x, s.tr]); s.tr = s.tr * 0.70711 + 0.29289 * x; return s.out.read(s.kc(z))
    def learn(s, nxt, nxt_say, fast=True): s.out.learn(onehot(nxt_say), ETA * (GAIN if LESSON else 1.0))
    def reinforce(s, a, da): s.out.reinforce(a, da, ETA * QG)
    def scores(s, p): return p
class HIP:                                  # L3 hippocampus (+ L4 cortex when cortex=True)
    def __init__(s, cortex):
        g = torch.Generator().manual_seed(SEED); s.dg = Expand(KDG, KWDG, g)
        s.fi3 = torch.randint(0, KDG, (K3, 60), generator=g); s.rec = torch.zeros((K3, K3), dtype=torch.float16)
        s.fast = WordCells(K3, g, zero=True); s.cx = Expand(KC, KWC, g) if cortex else None
        s.slow = WordCells(KC if cortex else KDG, g); s.reset()
    def reset(s): s.tr = torch.zeros(L); s.lt = torch.zeros(L)
    def hear(s, x):
        z = torch.cat([x, s.tr]); s.tr = s.tr * 0.70711 + 0.29289 * x
        dga = s.dg(z); v = torch.zeros(KDG); v[dga] = 1; u3 = v[s.fi3].sum(1) + 1e-3 * torch.rand(K3)
        a3 = torch.topk(u3, KW3).indices; u3 = u3 + BETA * s.rec[:, a3].float().sum(1) / KW3 * u3.max()   # CA3 recurrent completion (one pass)
        s.a3 = torch.topk(u3, KW3).indices
        return s.fast.read(s.a3) + s.slow.read(s.cx(z) if s.cx is not None else dga)
    def learn(s, nxt, nxt_say, fast=True):
        t = onehot(nxt_say)
        if fast and LESSON:                 # one-shot-ish episodic write + CA3 auto-association
            s.fast.learn(t, ETAF); i = s.a3; s.rec[i[:, None], i[None, :]] = 1
        s.slow.learn(t, ETA * (GAIN if LESSON else 1.0))
    def reinforce(s, a, da): s.fast.reinforce(a, da, ETA * QG); s.slow.reinforce(a, da, ETA * QG)
    def scores(s, p): return p
LESSON = False                              # True while the current line is a parent's lesson (set by the world loop)
class Count:                                # CONTROL oracles: count tables over the word stream
    def __init__(s, bag): s.bag = bag; s.rows = {}; s.reset()
    def reset(s): s.h = {}; s.key = ()
    def hearw(s, i):
        if s.bag == 'prefix':
            s.key = () if WORDS[i] == '.' else s.key + (i,); r = s.rows.get(s.key); return torch.zeros(NS) if r is None else r.clone()
        if s.bag: s.h = {w: v * BAGD for w, v in s.h.items() if v * BAGD > BAGD ** 8}
        else: s.h = {}
        s.h[i] = s.h.get(i, 0) + 1.0; sc = torch.zeros(NS)
        for w, v in s.h.items():
            r = s.rows.get(w)
            if r is not None: sc += v * r / r.sum().clamp(min=1)
        return sc
    def learn(s, nxt, nxt_say):
        if nxt_say < 0: return
        if s.bag == 'prefix':
            r = s.rows.get(s.key)
            if r is None: r = s.rows[s.key] = torch.zeros(NS)
            r[nxt_say] += 1; return
        for w, v in s.h.items():
            r = s.rows.get(w)
            if r is None: r = s.rows[w] = torch.zeros(NS)
            r[nxt_say] += v
    def scores(s, p): return p
    @property
    def tr(s): return dict(s.h)
    @tr.setter
    def tr(s, v): s.h = v
    lt = None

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
        s.fi = [torch.cat([torch.randint(0, L, (s.kp, FAN // 2), generator=g), L + torch.randint(0, L, (s.kp, FAN - FAN // 2), generator=g)], 1) if nm == 'mix'
                else torch.randint(0, L, (s.kp, FAN), generator=g) for nm in pools]; s.fw = [0.5 + 0.5 * torch.rand((s.kp, FAN), generator=g) for _ in pools]
        s.wv = 0.4 + 0.2 * torch.rand((NS, s.kp * len(pools)), generator=g)   # word cells <- all pool cells
        s.n = s.kwp * len(pools); s.reset()
        if SLOW: s.ws = torch.zeros((NS, s.kp * len(pools)))
    def reset(s): s.tr = torch.zeros(L); s.lt = torch.zeros(L)
    def hear(s, x):
        src = {'cur': x, 'short': s.tr, 'long': s.lt, 'mix': torch.cat([x, s.tr])}; acts = []
        for j, nm in enumerate(s.pools):
            u = (src[nm][s.fi[j]] * s.fw[j]).sum(1); acts.append(torch.topk(u, s.kwp).indices + j * s.kp)
        s.tr = s.tr * 0.70711 + 0.29289 * x; s.lt = s.lt * 0.9 + 0.1 * x          # normalised traces (past words only at next step)
        s.act = torch.cat(acts); s.D = s.wv[:, s.act]; p = s.D.sum(1) / s.n
        if SLOW: s.DS = s.ws[:, s.act]; p = p + s.DS.sum(1) / s.n
        return p
    def learn(s, nxt, nxt_say, fast=True):
        t = torch.zeros(NS)
        if nxt_say >= 0: t[nxt_say] = 1.0
        if fast:
            e = ETA * (GAIN if LESSON else 1.0); p = s.D.sum(1) / s.n; s.wv[:, s.act] = (s.D + e * (t - p)[:, None]).clamp(0, 1)
        if SLOW and LESSON:
            ps = s.DS.sum(1) / s.n; s.ws[:, s.act] = (s.DS + ETA * SLOW * (t - ps)[:, None]).clamp(0, 1)
    def scores(s, p): return p

B = MB() if ARM == 'mb' else HIP(ARM == 'cls') if ARM in ('hip', 'cls') else V0() if ARM == 'v0' else Count('prefix' if ARM == 'prefix' else ARM == 'bag') if ARM in ('bigram', 'bag', 'prefix') else V2({'v2': ['cur', 'short', 'long'], 'v2nolong': ['cur', 'short'], 'v2mix': ['cur', 'short', 'mix']}[ARM])
def hear(i): return B.hearw(i) if isinstance(B, Count) else B.hear(lines(i))
def learn(i): return B.learn(None if isinstance(B, Count) else lines(i), SAYPOS.get(i, -1))
def rank(p, tgt):                           # ties count half (an all-zero / blank answer is NOT a hit)
    sc = B.scores(p); t = sc[SAYPOS[tgt]]; return float((sc > t).sum()) + float((sc == t).sum() - 1) / 2
LES = gzip.open(os.path.join(BIG, 'lessons.txt.gz'), 'rt').read().split('\n'); PROBES = json.load(open(os.path.join(BIG, 'probes.json')))
NBR = json.load(open(os.path.join(HERE, 'probes_nbr.json'))) if os.path.exists(os.path.join(HERE, 'probes_nbr.json')) else {}
# unseen-by-similarity (chat 14): neighbour = another subject TAUGHT the same relation+target (make_nbr.py); bin by the best organ-code
# overlap among neighbours already reached: none | lo (<14 of 64, median) | hi (>=14). Random word pairs overlap ~4.
def simbin(pr, tg):
    ov = [o for li, o in NBR.get(pr + '|' + tg, []) if li < lno]
    return 'none' if not ov else 'hi' if max(ov) >= 14 else 'lo'
lno = 0
def probe():
    keep = (B.tr, B.lt) if isinstance(B, Count) else (B.tr.clone(), B.lt.clone()); res = {}
    for nm, items in PROBES.items():
        h1 = h5 = n = 0; sb = {'none': (0, 0), 'lo': (0, 0), 'hi': (0, 0)}
        for pr, tg, li in items:
            if nm == 'seen' and li >= lno: continue
            ws = [IX[t] for t in tokens(pr) if t in IX]
            if not ws or tg not in IX or IX[tg] not in SAYPOS: continue
            B.reset()
            for w in ws: p = hear(w)
            rk = rank(p, IX[tg]); h1 += rk == 0; h5 += rk < 5; n += 1
            if nm == 'unseen': b = simbin(pr, tg); sb[b] = (sb[b][0] + (rk < 5), sb[b][1] + 1)
        if nm == 'unseen':
            for b, (hh, nn) in sb.items(): res['unseen_top5_' + b] = round(hh / max(nn, 1), 3); res['unseen_n_' + b] = nn
        res[nm + '_top1'] = round(h1 / max(n, 1), 3); res[nm + '_top5'] = round(h5 / max(n, 1), 3); res[nm + '_n'] = n
    if isinstance(B, Count): B.tr = keep[0]; B.key = ()
    else: B.tr, B.lt = keep
    return res
QREL = (' is a', ' is the opposite of', ' is used for', ' is', ' has a', ' is part of a')
PFACT = {(pr, t) for v in PROBES.values() for pr, t, li in v}; QB = None
def quiz():                                 # PRESSURE: answer probe-type prompts from taught lessons; DA = reward only
    global QB, LESSON
    if QB is None:
        QB = []
        for li, line in enumerate(LES[:200000]):
            for st in line.split(' . '):
                w = st.strip(' .').split()
                if len(w) < 3 or w[-1] not in IX or IX[w[-1]] not in SAYPOS: continue
                pr = ' '.join(w[:-1])
                if any(pr.endswith(r) for r in QREL) and (pr, w[-1]) not in PFACT: QB.append((li, pr, IX[w[-1]]))
        QB.sort(); print('quiz bank', len(QB), flush=True)
    import bisect
    n = bisect.bisect_left(QB, (lno,)); keep = (B.tr.clone(), B.lt.clone(), LESSON); LESSON = False; hit = 0
    if n == 0: LESSON = keep[2]; return 0.0
    for _ in range(QN):
        li, pr, tg = QB[int(n * RNG.random())]; B.reset()
        for w in [IX[t] for t in tokens(pr) if t in IX]: p = hear(w)
        a = int(torch.argmax(B.scores(p))); da = a == SAYPOS[tg]; hit += da; B.reinforce(a, da)
    B.tr, B.lt, LESSON = keep; return hit / QN
QACC = []
def sleep():                                # replay taught lesson lines through the slow store only
    global LESSON
    keep = (B.tr.clone(), B.lt.clone(), LESSON); LESSON = True
    for _ in range(SLEEPN):
        ws = [IX[t] for t in tokens(LES[int(lno * RNG.random())]) if t in IX]; B.reset()
        for a, b in zip(ws, ws[1:]): B.hear(lines(a)); B.learn(lines(b), SAYPOS.get(b, -1), fast=False)
    B.tr, B.lt, LESSON = keep
f = open(LIB, 'rb'); RNG = np.random.default_rng(SEED)
log = open(os.path.join(LD, 'life.jsonl'), 'w'); T0 = time.time(); step = 0; nline = 0; prev = None; r1 = r5 = rn = 0
while step < STEPS:
    nline += 1; LESSON = bool(PEVERY and nline % PEVERY == 0)
    if PEVERY and nline % PEVERY == 0:
        if lno > 0 and RNG.random() < REPLAY: raw = LES[int(lno * RNG.random() ** 2)]
        else: raw = LES[lno % len(LES)]; lno += 1
    else:
        raw = f.readline().decode('utf8', 'ignore')
        if not raw: f.seek(0); continue
    for w in [IX[t] for t in tokens(raw) if t in IX]:
        if prev is not None:
            p = hear(prev)
            if step % 8 == 0 and w in SAYPOS: rk = rank(p, w); r1 += rk == 0; r5 += rk < 5; rn += 1
            learn(w); step += 1
            if SLEEP and lno > 0 and step % SLEEP == 0: sleep()
            if QUIZ and step % QUIZ == 0: QACC.append(quiz())
            if step % LOGS == 0:
                rec = dict(step=step, lessons=lno, quiz=round(float(np.mean(QACC)), 3) if QACC else None, acc1=round(r1 / max(rn, 1), 4), acc5=round(r5 / max(rn, 1), 4), sec=round(time.time() - T0, 1))
                if step % PROBE_EVERY == 0: rec.update(probe())
                log.write(json.dumps(rec) + '\n'); log.flush(); print(ARM, json.dumps(rec), flush=True); r1 = r5 = rn = 0; QACC.clear()
        prev = w
log.write(json.dumps(dict(stopped=step)) + '\n')
