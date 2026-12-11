# iPad neuron bench N9: floor on the plateau h (Rule 4 arm 1 of 2; arm 2 = leaner event loop). Grid fixed in advance (committed before any run).
# Why: N7 + E3 showed the sub trace floor (F 1024 on xbar, e) keeps E3 exact and cuts awake .655 -> .337, but h (tau 200) keeps a third
# of contacts awake, so the event form stays 1.6x slower than dense. A subtractive floor Fh on h's decay kills h in ~200 ln(327/Fh) ticks
# (Fh < 327) or < 65536/Fh ticks (Fh > 327): Fh 64 ~325, 128 ~190, 256 ~50, 1024 < 64. gap45 needs h across 45+ ticks.
# PREDICTION: Fh <= 128 keeps learning; Fh >= 256 loses gap45 POS (long memory). Awake falls with Fh; event < dense only if awake < ~.2.
# Base: the E law + sub trace floor 1024 (N7, hash 3c32c307...). Rows: base, Fh in {64, 128, 256, 1024}, E law (no floors), base learning-OFF.
# Holdout S=1024 fresh seeds 117M. E3 check per row (8 worlds x 90 trials): exactness, awake incl. h, dense vs event seconds. Host named.
# KEEPS (tightened after the N7 flag): score within .01 of base, every NEG row (gap45, cue10, decoy, cue10_dec) within .03, gap45 POS within .03.
# PAYS: KEEPS and event seconds < dense seconds, with 0 mismatches.
import sys, os, json, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import eli2_body as B
from n4_grid import genome, bench
from m1_layouts import host

RG_LAW = dict(gpl=1.5, ap=.995, kih=.75)
ROWS = [('base', 1024, 0)] + [(f'Fh{f}', 1024, f) for f in (64, 128, 256, 1024)] + [('E', 0, 0)]


def xvec(fl, fh):
    return np.array([32768, 0, 0, 65536, 0, 1, 1, 0, 0, 0, 1 if fl else 0, fl, 0, fh], np.int64)


if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    TH = TH0.copy(); TH[7] = 0; G = genome(G0, RG_LAW); out = {'host': host()}
    for name, fl, fh in ROWS:
        out[name] = dict(on=bench(G, TH, PH, LUT, xvec(fl, fh), 1024, 117_000_000))
        if name == 'base': out[name]['off'] = bench(G, TH, PH, LUT, xvec(fl, fh), 1024, 117_000_000, 0)
        e3 = subprocess.run([sys.executable, os.path.join(HERE, 'e3_check.py'), '8', '90', '4096', str(fl), str(fh)], capture_output=True, text=True)
        out[name]['e3'] = json.loads([l for l in e3.stdout.splitlines() if l.startswith('{')][-1])
        print(name, json.dumps(out[name]), flush=True)
        json.dump(out, open(os.path.join(HERE, 'n9_hfloor.json'), 'w'), indent=1)
