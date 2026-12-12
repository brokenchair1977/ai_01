# ELI BIG LESSONS (chat 14, 12-11; Brian: "teach eli to associate and learn talk/English concepts/contexts objects object
# actions. Correlation, prediction"). A parent teaching common sense, the way a child hears it: objects and what they are,
# what they can do, what they are for, where they are, what they have, what they cause, opposites. Source = ConceptNet 5.7
# (English edges), a library read as a world. Concepts ordered COMMON FIRST (story frequency); each lesson line = facts about
# one concept + its WordNet line (parent.txt). Held out: PROBES (never taught) and SEEN probes (taught) to measure association
# and prediction: prompt "a dog can" -> target "bark". Measurement only, never fed back as a teacher.
import os, re, random, collections, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'hybrid', 'data')
from organ import tokens
T = {'/r/IsA': 'a {h} is a {t} .', '/r/UsedFor': 'a {h} is used for {t} .', '/r/AtLocation': 'you find a {h} in the {t} .',
     '/r/CapableOf': 'a {h} can {t} .', '/r/HasProperty': 'a {h} is {t} .', '/r/PartOf': 'a {h} is part of a {t} .', '/r/HasA': 'a {h} has a {t} .',
     '/r/Causes': '{h} makes {t} .', '/r/HasSubevent': 'when you {h} you {t} .', '/r/HasPrerequisite': 'to {h} you need to {t} .',
     '/r/MotivatedByGoal': 'you {h} because you want to {t} .', '/r/Desires': 'a {h} wants to {t} .', '/r/ReceivesAction': 'a {h} can be {t} .',
     '/r/MadeOf': 'a {h} is made of {t} .', '/r/Antonym': '{h} is the opposite of {t} .', '/r/SimilarTo': '{h} is like {t} .',
     '/r/CausesDesire': '{h} makes you want to {t} .', '/r/MannerOf': 'to {h} is a way to {t} .', '/r/Synonym': '{h} means {t} .'}
PROBE_REL = {'/r/IsA', '/r/UsedFor', '/r/AtLocation', '/r/CapableOf', '/r/HasProperty', '/r/PartOf', '/r/MadeOf', '/r/Antonym', '/r/HasA'}
IX = {str(w) for w in np.load(os.path.join(HERE, 'organ.npz'))['words']}
SAY = {str(w) for w in np.load(os.path.join(HERE, 'organ.npz'))['words'][np.load(os.path.join(HERE, 'organ.npz'))['say']]}
c = collections.Counter(tokens(open(os.path.join(D, 'TinyStories-train.txt')).read(200_000_000)))
from nltk.corpus import stopwords
STOP = set(stopwords.words('english'))
def node(s): return s.split('/')[3].replace('_', ' ')
facts = collections.defaultdict(list); seen_pair = set()
for ln in open(os.path.join(D, 'cn_en.tsv')):
    r, a, b = ln.rstrip('\n').split('\t')
    if r not in T: continue
    h, t = node(a), node(b)
    if h == t or (h, t, r) in seen_pair: continue
    if not all(x in IX for x in h.split() + t.split()): continue
    if any(x in STOP for x in h.split()) or all(x in STOP for x in t.split()) or len(t.split()) > 4 or len(h.split()) > 2: continue
    seen_pair.add((h, t, r)); facts[h].append((r, t))
def freq(phrase): return min(c.get(x, 0) for x in phrase.split())
heads = sorted(facts, key=lambda h: (-freq(h), h))
wnl = {}
for ln in open(os.path.join(HERE, 'parent.txt')): wnl[ln.split(' ', 1)[0]] = ln.strip()
rnd = random.Random(7); probes, seenp, nfact = [], [], 0
with open(os.path.join(HERE, 'lessons.txt'), 'w') as f:
    for li, h in enumerate(heads):
        fs = facts[h]; rnd.shuffle(fs); out = []
        for r, t in fs[:16]:
            s = T[r].format(h=h, t=t)
            if r in PROBE_REL and t in SAY and freq(h) >= 50 and ' ' not in t:
                pr = s[:s.rindex(' ' + t + ' .')]
                if len(probes) < 400 and rnd.random() < .08: probes.append((pr, t, li)); continue   # held out: never taught
                if len(seenp) < 400 and li < 20000 and rnd.random() < .3: seenp.append((pr, t, li))
            out.append(s); nfact += 1
        if ' ' not in h and h in wnl: out.append(wnl[h])
        f.write(' '.join(out) + '\n')
json.dump(dict(unseen=probes, seen=seenp), open(os.path.join(HERE, 'probes.json'), 'w'))
print('concepts', len(heads), 'facts taught', nfact, 'probes unseen/seen', len(probes), len(seenp))
