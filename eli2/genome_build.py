# ELI2 E0: float reference genome -> integer genome.npz (spec v0.2 §5). Built ONCE on Aster; decode runs in float32 (torch) with half-even rounding -- the blob is the authority.
# The dendrite LUT is stored, so no port ever evaluates exp/sigmoid. Usage: python genome_build.py  (reads ref_genome.npy)
import os, sys, hashlib, numpy as np, torch
os.environ['MB_WIDE'] = '1'; sys.path.insert(0, os.path.abspath('../CELL_EVO'))
import cellevo as C, mb
g = torch.tensor(np.clip(np.load('ref_genome.npy'), -3.999, 3.999), dtype=torch.float64)[None]
p = C.decode(g.float()); L = mb.decode_layer(g[:, C.DD:mb.DDM].float())
f = lambda v: float(np.asarray(v.detach().double()).reshape(-1)[0])
Q = lambda v: int(round(v * 65536))
s = lambda q: 1 / (1 + np.exp(-q))
q = np.load('ref_genome.npy')[mb.DDM + 9:]                                   # plateau genes after T2 (8) + gph (1)
gpl = 1.5 * max(2 * s(q[0]) - 1, 0); ap = .9 + .099 * s(q[1]); kih = 2 * s(q[2]); gti = 3 * s(q[4])
d = {k: f(v) for k, v in p['dend'].items()}
G = [Q(f(p[k])) for k in ('av', 'aa', 'ba', 'ax', 'ay', 'ac', 'ae', 'wus', 'w0')] + [Q(d['b'])]
G += [int(round(f(L['K']))), int(round(f(L['fan']))), int(round(f(L['finh']))), Q(f(L['thr'])), Q(f(L['ginh'])), Q(f(L['akc'])), Q(f(L['hk'])), Q(f(L['gapl']))]
G += [Q(gpl), Q(ap), Q(kih), Q(gti), int(round(f(p['eta']) * 2 ** 32))]
TH = np.array([Q(v) for v in np.asarray(p['th']).reshape(-1)], np.int64); PH = np.array([Q(v) for v in np.asarray(p['ph']).reshape(-1)], np.int64)
u = np.arange(16384) / 256.0
F = d['b'] * u + d['h'] * (d['a'] / (1 + np.exp(-d['k'] * (u - d['c']))) + (1 - d['a']) * np.exp(-((u - d['c']) / d['wd']) ** 2))
LUT = np.round(F * 65536).astype(np.int64)
G = np.array(G, np.int64)
np.savez('genome.npz', G=G, TH=TH, PH=PH, LUT=LUT)
print('G', G.tolist()); print('TH', TH.tolist()); print('PH', PH.tolist())
print('sha256', hashlib.sha256(G.tobytes() + TH.tobytes() + PH.tobytes() + LUT.tobytes()).hexdigest())
