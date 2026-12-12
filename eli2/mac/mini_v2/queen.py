# QUEEN STEP (chat 14 / Brian 12-12): a small genome evolves structure under pressure. Genes: ARM (mb | cls), FANE (claws), K / KC (pool
# size), KW / KWC (sparsity), KWDG, GAIN (DA on lessons), QUIZ on/off. Fitness = unseen top-5 on lo+hi bins (subjects with a taught
# similar neighbour), pooled over the probes at half and full life (more probes, less noise). Pop 6, keep 2, mutate; 5 generations.
# Runs on ASTER (chat 14): env POP 12, KEEP 3, GENS 5, QSTEPS 600000, PY, BIG (eli_big dir), LIB (TinyStories head). ~2.5 GB RAM per life.
# make_nbr.py writes probes_nbr.json next to mini_life.py (needed for the lo/hi bins).
import os, json, random, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); QD = os.path.join(HERE, 'queen'); PY = os.environ.get('PY', 'python3')
R = random.Random(1); POP, KEEP, GENS, STEPS = int(os.environ.get("POP", 12)), int(os.environ.get("KEEP", 3)), int(os.environ.get("GENS", 5)), int(os.environ.get("QSTEPS", 600000))
SPACE = dict(ARM=['mb', 'cls'], FANE=[2, 3, 4, 6, 8, 12], K=[24000, 48000, 72000], KW=[24, 48, 96, 192, 384, 768, 1536, 3072],
             KC=[24000, 48000], KWC=[192, 768, 1536, 3072, 6144], KWDG=[24, 48, 96, 192], GAIN=[1, 2, 4, 8, 16], QUIZ=[0, 1000])
def rand(): return {k: R.choice(v) for k, v in SPACE.items()}
def mutate(g):
    g = dict(g)
    for k in R.sample(list(SPACE), 2):
        v = SPACE[k]; i = v.index(g[k]) if g[k] in v else 0; g[k] = v[max(0, min(len(v) - 1, i + R.choice([-1, 1])))] if len(v) > 2 else R.choice(v)
    return g
def fit(d):
    h = n = 0
    for l in open(os.path.join(d, 'life.jsonl')):
        r = json.loads(l)
        if r.get('step') in (STEPS // 2, STEPS) and 'unseen_n_lo_evo' in r:
            for b in ('lo_evo', 'hi_evo'): h += r['unseen_top5_' + b] * r['unseen_n_' + b]; n += r['unseen_n_' + b]
    return h / max(n, 1), n
os.makedirs(QD, exist_ok=True); pop = [rand() for _ in range(POP)]; hist = []
for gen in range(GENS):
    procs = []
    for i, g in enumerate(pop):
        d = os.path.join(QD, f'g{gen}_{i}'); env = dict(os.environ, STEPS=str(STEPS), NT=os.environ.get('QNT','1'), SLEEP='20000', **{k: str(v) for k, v in g.items()})
        procs.append((g, d, subprocess.Popen([PY, '-u', os.path.join(HERE, 'mini_life.py'), d], env=env, stdout=open(d + '.out', 'w'), stderr=subprocess.STDOUT)))
    for _, _, p in procs: p.wait()
    scored = []
    for g, d, p in procs:
        try: f, n = fit(d)
        except Exception as e: f, n = -1, 0
        if n == 0: print('LIFE FAILED', d, flush=True)
        scored.append((f, n, g, d)); hist.append(dict(gen=gen, fit=f, n=n, genome=g, dir=os.path.basename(d)))
    scored.sort(key=lambda x: -x[0]); json.dump(hist, open(os.path.join(QD, 'queen.json'), 'w'), indent=1)
    print('gen', gen, [(round(f, 3), n, g) for f, n, g, _ in scored], flush=True)
    par = [g for _, _, g, _ in scored[:KEEP]]; pop = par + [mutate(R.choice(par)) for _ in range(POP - KEEP)]
print('done', flush=True)
