import sys; sys.path.insert(0, '..'); import numpy as np, eli2_body as B
G, TH, PH, LUT = B.load('../genome.npz')
for name, th in (('base', TH), ('TH7_0', np.where(np.arange(16) == 7, 0, TH))):
    row = []
    for i, (c, (N, cue, gap, dec, bur, Tf)) in enumerate(B.CONDS.items()):
        R, Y, _, _ = B.run_worlds(1024, 93_000_000 + 104729 * i, G, th, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, 90, Tf, 1)
        row.append(f'{c} {B.score(R, Y, 30)}')
    print(name, ' | '.join(row), flush=True)
