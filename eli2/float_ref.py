# ELI2 E0 float reference (12-09): R2_wide law + plateau (g1 a.95 k1.5, tile inh gti 1.5, loops off), NO organ push (pk=po=0, gph=0).
# Writes ref_genome.npy (the full float gene vector) and, with arg 'run', scores holdout v1 + the ROBUST2 battery at S=256 fresh seeds.
import os, sys, json, numpy as np, torch
os.environ['MB_WIDE'] = '1'; sys.path.insert(0, os.path.abspath('../CELL_EVO'))
import cellevo as C, mb; mb.install()
import thrum2 as T2, thrum2b as T2B, thrum2e as E, robust2 as R2, holdout as H
x = np.load('../CELL_EVO/runs/R2_wide/law_mean.npy')
g_np = np.concatenate([x, np.zeros(8), [-3.], [1.609, .02, 1.0986, -1., 0.]])        # T2 genes (overridden below), gph, plateau
np.save('ref_genome.npy', g_np)
def set_ref(P):
    q = {k: torch.zeros(2 * P, device=C.dev) for k in ('wr', 'gj', 'gfi', 'aad', 'bad', 'ton', 'pk', 'po')}
    q['aad'] += .9; T2.CUR['q'] = q; T2B.CUR['gph'] = torch.zeros(2 * P, device=C.dev)
    g = torch.tensor(g_np, dtype=torch.float32, device=C.dev)[None]; E.set_e(g)
if __name__ == '__main__' and sys.argv[1:] == ['run']:
    g = torch.tensor(np.clip(g_np, -3.999, 3.999), dtype=torch.float32, device=C.dev)[None]; set_ref(1)
    out = {}
    r = H.holdout(g[:, :mb.DDM], S=int(os.environ.get("SREF", 256)), seed=91_000_000)
    out['holdout'] = {c: [round(float(r[c][0]), 3), round(float(r[c + '_pos'][0]), 3), round(float(r['off_' + c][0]), 3)] for c, _ in H.CONDS}
    print(json.dumps(out['holdout']), flush=True)
    o = R2.robust2_mb(g[:, :mb.DDM], S=256, seed=92_000_000)
    out['battery'] = {k: round(float(v[0]), 3) for k, v in o.items() if k.startswith('pass')}
    print(json.dumps(out['battery']), flush=True)
    json.dump(out, open('ref_float_scores.json', 'w'), indent=1)
