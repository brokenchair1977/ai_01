import sys, numpy as np, hashlib; sys.path.insert(0, '../bench_drift'); import body_h as H; from common import *
for s in range(6):
    a = H.world_life(s, 7, G_RG, TH_B, PH0, LUT, 25, F.Q32(.3), F.Q32(.02), 45, 1, 1, 60, 0, 1, np.zeros(3, np.int64))
    b = F.world_life(s, 7, G_RG, TH_B, PH0, LUT, 25, F.Q32(.3), F.Q32(.02), 45, 1, 1, 60, 0, 1, np.zeros(3, np.int64), np.zeros(3, np.int64))
    print(s, all((x == y).all() if hasattr(x, 'all') else x == y for x, y in zip(a, b)))
