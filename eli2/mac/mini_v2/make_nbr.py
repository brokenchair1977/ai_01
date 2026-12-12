# For each UNSEEN probe (subject h, held-out fact "<pr> t"), find NEIGHBOURS: other subjects h' whose lesson taught the SAME relation+target
# ("... is a tool") and their lesson index; similarity = organ-code overlap |ON[h] & ON[h']| (of 64 on). Used for unseen-by-similarity.
import os, gzip, json, numpy as np
BIG = os.environ.get('BIG') or next(p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ai_01_push', 'eli2', 'aster', 'eli_big'), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'aster', 'eli_big')) if os.path.exists(p))
Z = np.load(os.path.join(BIG, 'organ.npz')); IX = {w: i for i, w in enumerate(Z['words'])}; ON = Z['on']
LES = gzip.open(os.path.join(BIG, 'lessons.txt.gz'), 'rt').read().split('\n'); P = json.load(open(os.path.join(BIG, 'probes.json')))
def subj(pr):
    w = pr.split(); w = w[1:] if w[0] in ('a', 'an', 'the') else w
    for k in range(len(w), 0, -1):
        h = ' '.join(w[:k]); rest = ' '.join(w[k:])
        if rest.startswith(('is ', 'can ', 'has ', 'means ', 'is used', 'is like', 'is the', 'is part')): return h, rest
    return w[0], ' '.join(w[1:])
want = {}
for pr, t, li in P['unseen']:
    h, rel = subj(pr); want.setdefault((rel, t), []).append((pr, h))
nb = {}
for li, line in enumerate(LES):
    for s in line.split(' . '):
        s = s.strip(' .'); 
        for (rel, t), lst in want.items():
            tail = ' ' + rel + ' ' + t
            if s.endswith(tail):
                h2 = s[:-len(tail)].split(); h2 = h2[1:] if h2 and h2[0] in ('a', 'an', 'the') else h2
                if len(h2) != 1 or h2[0] not in IX: continue
                for pr, h in lst:
                    if h2[0] != h and h.split()[-1] in IX:
                        ov = len(set(ON[IX[h.split()[-1]]].tolist()) & set(ON[IX[h2[0]]].tolist()))
                        nb.setdefault(pr + '|' + t, []).append((li, ov))
json.dump(nb, open('probes_nbr.json', 'w'))
mx = [max(o for _, o in v) for v in nb.values()]
print('unseen probes with >=1 neighbour', len(nb), 'of', len(P['unseen']), '| max-overlap pctl 25/50/75/90', np.percentile(mx, [25, 50, 75, 90]) if mx else None)
# random baseline overlap
r = np.random.default_rng(0); a = r.integers(0, len(ON), 2000); b = r.integers(0, len(ON), 2000)
print('random pair overlap mean', np.mean([len(set(ON[i].tolist()) & set(ON[j].tolist())) for i, j in zip(a, b)]))
