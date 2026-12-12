# ELI BIG PARENT stream (chat 14, 12-11; Brian: "Train her"). A parent explaining words, like to a child: every word in
# ELI's organ, COMMON WORDS FIRST (library frequency), each line = a few short plain sentences from WordNet (a library, read
# as a world like the stories): "dog is a animal . dog is like hound . dog means a member of the genus canis ... ."
# Output: parent.txt (one word per line). life.py interleaves it with the stories.
import re, collections, os, numpy as np
from nltk.corpus import wordnet as wn
HERE = os.path.dirname(os.path.abspath(__file__))
from organ import tokens
LIB = os.path.join(HERE, '..', 'hybrid', 'data', 'TinyStories-train.txt')
c = collections.Counter(tokens(open(LIB).read(200_000_000)))
words = [str(w) for w in np.load(os.path.join(HERE, 'organ.npz'))['words'] if w != '.']
words.sort(key=lambda w: (-c.get(w, 0), w))
def clean(s): return re.sub(r'\s+', ' ', re.sub(r"[^a-z' ]", ' ', s.lower().replace('_', ' '))).strip()
from nltk.corpus import stopwords
STOP = set(stopwords.words('english'))
n = 0
with open(os.path.join(HERE, 'parent.txt'), 'w') as f:
    for w in words:
        if w in STOP: continue
        ss = [x for x in wn.synsets(w) if w in [l.name() for l in x.lemmas()]]   # meanings NAMED by this exact lowercase word
        if not ss: continue
        out = []
        for s in ss[:2]:
            h = s.hypernyms()
            if h: out.append(f"{w} is a {clean(h[0].lemmas()[0].name())} .")
            syn = [clean(l.name()) for l in s.lemmas() if l.name().lower() != w][:1]
            if syn: out.append(f"{w} is like {syn[0]} .")
            ant = [clean(a.name()) for l in s.lemmas() for a in l.antonyms()][:1]
            if ant: out.append(f"{w} is the opposite of {ant[0]} .")
        out.append(f"{w} means {clean(ss[0].definition())} .")
        if ss[0].examples(): out.append(clean(ss[0].examples()[0]) + ' .')
        f.write(' '.join(out) + '\n'); n += 1
print('parent lines', n)
