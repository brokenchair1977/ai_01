# ELI BIG word organ (frozen, inherited "knowledge DNA" sense): every English word -> L=1024 lines, KON=64 on.
# Words = WordNet single-word lemmas + every type seen >= 3 times in the first 200 MB of the library + '.'.
# MiniLM embedding (mean-centred) -> fixed random projection -> top-KON lines. Also SAY = the words ELI may speak
# (library types seen >= 20 times). Output: organ.npz (words, on[N, KON] int16, say[] indices).
import re, collections, numpy as np, os
from nltk.corpus import wordnet as wn
from sentence_transformers import SentenceTransformer
HERE = os.path.dirname(os.path.abspath(__file__)); LIB = os.path.join(HERE, '..', 'hybrid', 'data', 'TinyStories-train.txt')
L, KON = 1024, 64
TOK = re.compile(r"[a-z']+|[.!?]")
def tokens(text): return ['.' if t in '.!?' else t for t in TOK.findall(text.lower().replace('<|endoftext|>', ' . '))]
if __name__ == '__main__':
    c = collections.Counter(tokens(open(LIB).read(200_000_000)))
    wnw = {l.lower() for l in wn.all_lemma_names() if l.isalpha()}
    words = sorted(wnw | {w for w, n in c.items() if n >= 3} | {'.'})
    print('words', len(words), 'library types', len(c))
    E = SentenceTransformer('all-MiniLM-L6-v2', device='cuda').encode(words, batch_size=2048, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    E -= E.mean(0); E /= np.linalg.norm(E, axis=1, keepdims=True)
    R = np.random.default_rng(12).standard_normal((E.shape[1], L)).astype(np.float32); Z = E @ R; Z = (Z - Z.mean(0)) / Z.std(0)
    on = np.argsort(-Z, 1)[:, :KON].astype(np.int16)
    ix = {w: i for i, w in enumerate(words)}; say = np.array(sorted(ix[w] for w, n in c.items() if n >= 20 and w in ix), np.int32)
    np.savez_compressed(os.path.join(HERE, 'organ.npz'), words=np.array(words), on=on, say=say)
    import torch
    C = torch.zeros((len(say), L), device='cuda'); C[torch.arange(len(say))[:, None], torch.tensor(on[say]).long().cuda()] = 1
    H = (L * 0 + 2 * KON - 2 * (C @ C.T)); H.fill_diagonal_(999); print('say', len(say), 'min Hamming among SAY words', int(H.min()), 'median NN', float(H.min(1).values.median()))
