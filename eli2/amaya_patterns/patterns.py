# Amaya corpus patterns, local scripts only (no AI). Reads ~/ScienceAI/data/eli_lit.db + text/*.txt.
# 1 index  2 text  3 term frequency  4 TF-IDF + k-means (numpy) + cross-paper co-occurring terms  5 repeated equations/numbers  6 PATTERNS.md
import re, json, sqlite3, collections, numpy as np
from pathlib import Path
DB = Path.home() / "ScienceAI/data/eli_lit.db"; TX = Path.home() / "ScienceAI/data/eli_lit/text"
STOP = set("""a about above after again against all also am an and any are as at be because been before being below between both but by can could did do does
doing down during each few for from further had has have having he her here hers him his how i if in into is it its itself just me more most my no nor not
now of off on once only or other our out over own same she should so some such than that the their them then there these they this those through to too
under until up very was we were what when where which while who whom why will with you your et al fig figure table shown show shows using used use based
however thus therefore within may one two three respectively data results study studies paper model models different well also high low new first second
certified perpetuity funder granted posted preprint biorxiv medrxiv license licence copyright holder author authors reviewed peer display speci signi fi ﬁ cant cantly nition ned et al doi org https http www can found found observed show suggest suggesting each per within across among without total via ref refs supplementary""".split())
con = sqlite3.connect(DB)
meta = {r[0].rsplit('/', 1)[-1]: r[1:] for r in con.execute("select id,title,year,venue,doi from works")}
qs = collections.defaultdict(set)
for w, q in con.execute("select work_id,q from qtag"): qs[w.rsplit('/', 1)[-1]].add(q)
docs = {}
for f in sorted(TX.glob('*.txt')):
    t = f.read_text(errors='ignore'); docs[f.stem] = t
ids = list(docs)
tok = lambda t: [w for w in re.findall(r"[a-z][a-z\-]{2,}", t.lower()) if w not in STOP]
toks = {i: tok(docs[i]) for i in ids}
out = ['# PATTERNS in the Amaya ELI-literature corpus (local scripts only, no AI)', f'{len(ids)} full texts; questions Q1-Q4.', '']
# 1 index
out += ['## 1. Index (title, year, words, questions)', '| id | year | words | Q | title |', '|---|---|---|---|---|']
for i in sorted(ids, key=lambda i: -(meta.get(i, (0, 0))[1] or 0)):
    m = meta.get(i, ('?', None, '', '')); out.append(f"| {i} | {m[1]} | {len(docs[i].split())} | {','.join(sorted(qs[i]))} | {(m[0] or '?')[:90].replace('|', '/')} |")
# 3 term frequency
tf_all = collections.Counter(w for i in ids for w in toks[i]); df = collections.Counter(w for i in ids for w in set(toks[i]))
out += ['', '## 3. Term frequency (top 60 overall; df = papers containing it)', ', '.join(f"{w} {c} (df {df[w]})" for w, c in tf_all.most_common(60))]
# 4 TF-IDF + k-means
V = [w for w, c in df.items() if 3 <= c <= .6 * len(ids)]; vi = {w: k for k, w in enumerate(V)}
X = np.zeros((len(ids), len(V)))
for r, i in enumerate(ids):
    for w, c in collections.Counter(toks[i]).items():
        if w in vi: X[r, vi[w]] = (1 + np.log(c)) * np.log(len(ids) / df[w])
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
K = 8; rng = np.random.default_rng(0); best = None
for rep in range(10):
    Cn = X[rng.choice(len(ids), K, replace=False)]
    for _ in range(50):
        lab = (X @ Cn.T).argmax(1); Cn = np.array([X[lab == k].mean(0) if (lab == k).any() else Cn[k] for k in range(K)]); Cn /= np.linalg.norm(Cn, axis=1, keepdims=True) + 1e-12
    sc = (X * Cn[lab]).sum()
    if best is None or sc > best[0]: best = (sc, lab, Cn)
_, lab, Cn = best
out += ['', f'## 4. TF-IDF clusters (k-means, k={K}, cosine)']
for k in np.argsort(-np.bincount(lab, minlength=K)):
    mem = [ids[r] for r in np.where(lab == k)[0]]
    if not mem: continue
    terms = [V[j] for j in np.argsort(-Cn[k])[:12]]
    out.append(f"- **C{k}** ({len(mem)} papers; Q {dict(collections.Counter(q for i in mem for q in qs[i]))}): {', '.join(terms)}")
    out.append('  - e.g. ' + ' / '.join((meta.get(i, ('?',))[0] or '?')[:60] for i in mem[:3]))
# cross-paper co-occurrence: term pairs in many papers across different questions, among top-idf-weighted terms
top = [V[j] for j in np.argsort(-X.sum(0))[:300]]; S = {i: set(toks[i]) for i in ids}
pairs = collections.Counter()
for i in ids:
    s = [w for w in top if w in S[i]]
    for a in range(len(s)):
        for b in range(a + 1, len(s)): pairs[(s[a], s[b])] += 1
def lift(p, c): return c * len(ids) / (df[p[0]] * df[p[1]])
cl = {i: int(lab[r]) for r, i in enumerate(ids)}
cross = [(p, c, lift(p, c), len({cl[i] for i in ids if p[0] in S[i] and p[1] in S[i]})) for p, c in pairs.items() if c >= 8]
cross = [x for x in cross if x[3] >= 3 and x[2] >= 2]; cross.sort(key=lambda x: -x[2])
out += ['', '## 4b. Cross-paper co-occurring term pairs (>=8 papers, spanning >=3 TF-IDF clusters, lift >=2, ranked by lift)']
out += [f"- {a} + {b}: {c} papers, lift {l:.1f}, clusters {nq}" for (a, b), c, l, nq in cross[:40]]
# 5 repeated equations and numbers with units
eq = collections.Counter(); nums = collections.Counter(); where = collections.defaultdict(set)
U = r"(ms|s|min|h|hours|days|years|yr|hz|khz|mv|v|nm|µm|um|mm|kt|ev|j|pj|fj|nj|%|bits?|kb|mb|gb|°c|k)"
for i in ids:
    for m in re.findall(r"[A-Za-zτθκσΔ][\w\s\(\)\^\*/\+\-·τθκσΔ]{0,25}=\s*[\w\(\)\^\*/\+\-\.·τθκσΔ ]{2,30}", docs[i]):
        k_ = re.sub(r"\s+", " ", m.strip())[:50]
        if len(k_) > 6 and not re.search(r'\b[pPnNrRtF]\s?[<=>]|\b(df|SD|SE|SEM|CI|doi|R2)\b', k_): eq[k_] += 1; where[('e', k_)].add(i)
    for m in re.findall(r"(\d+(?:\.\d+)?)\s?" + U + r"\b", docs[i], flags=re.I):
        k_ = f"{m[0]} {m[1].lower()}"; nums[k_] += 1; where[('n', k_)].add(i)
eqs = sorted([(k_, len(where[('e', k_)])) for k_ in eq if len(where[('e', k_)]) >= 2], key=lambda x: -x[1])
nms = sorted([(k_, len(where[('n', k_)])) for k_ in nums if len(where[('n', k_)]) >= 5], key=lambda x: -x[1])
out += ['', '## 5. Repeated equations (same string in >=2 papers; stats n/p/r excluded; repeats are often the same study in 2 versions)'] + [f"- `{k_}` x{c} papers" for k_, c in eqs[:30]]
out += ['', '## 5b. Repeated numbers with units (>=5 papers)', ', '.join(f"{k_} ({c})" for k_, c in nms[:80])]
# verified numbers from Amaya extraction (code-verified quotes): most common quantities
vq = collections.Counter()
for row, kept in con.execute("select row,kept from extraction"):
    try:
        for x in json.loads(row).get('numbers', []) if row.strip().startswith('{') else []:
            vq[str(x.get('quantity', '')).lower()[:40]] += 1
    except Exception: pass
if vq: out += ['', '## 5c. Most frequent verified quantities (Amaya extraction)', ', '.join(f"{k_} {c}" for k_, c in vq.most_common(40) if k_)]
Path('PATTERNS_AMAYA.md').write_text('\n'.join(out) + '\n'); print('wrote', len(out), 'lines;', len(ids), 'papers;', len(V), 'terms')
