import sys, numpy as np; sys.path.insert(0, 'ipadn'); import eli2_neuron as N, body_h as B
G, TH, PH, LUT = B.load('../genome.npz'); TH = TH.copy(); TH[7] = 0
GR = np.append(G.copy(), [0, 0]); GR[18], GR[19], GR[20], GR[23], GR[24] = 98304, 65208, 49152, 32768, 65536
Gi = GR[:23].copy(); X = np.array([32768, 0, 0, 65536, 0], np.int64)
ok = True
for s in range(6):
    a = B.world_life(s, 5, GR, TH, PH, LUT, 25, B.Q32(.3), B.Q32(.02), 45, 0, 0, 60, 0, 1, np.zeros(3, np.int64))
    b = N.world_life(s, 5, Gi, TH, PH, LUT, 25, B.Q32(.3), B.Q32(.02), 45, 0, 0, 60, 0, 1, X)
    ok &= all(np.array_equal(a[i], b[i]) for i in (0, 1, 4))
print('Aster body_h RG+TH7_0 == iPad eli2_neuron RG+TH7_0 on 6 worlds x 60 trials:', ok)
