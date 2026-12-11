# iPad speed probe (pure Python + numpy, no numba: iOS forbids JIT). Mimics one body tick: 600 cells x 25 inputs drive,
# threshold, 2 outputs x 600 contacts update. Prints ticks/second. Run: python3 bench_ipad.py
import time, platform
import numpy as np
r = np.random.default_rng(1); K, N = 600, 25
Wc = r.integers(0, 2, (K, N)).astype(np.int64); w = r.integers(0, 65536, (2, K)).astype(np.int64)
v = np.zeros(K, np.int64); xb = np.zeros(K, np.int64)
T = 20000; t0 = time.perf_counter()
for t in range(T):
    x = (r.random(N) < .05).astype(np.int64)
    v = (v * 58982 >> 16) + Wc @ x * 9000
    sp = v > 65536; v[sp] = 0
    xb = (xb * 52429 >> 16) + sp * 65536
    uo = w @ sp
    so = (uo > 3000000).astype(np.int64)
    w += ((xb[None, :] >> 8) * so[:, None] >> 16) - 1
    np.clip(w, 0, 65536, out=w)
dt = time.perf_counter() - t0
print(platform.machine(), platform.python_version(), 'numpy', np.__version__, '| ticks/s', round(T / dt), '| secs', round(dt, 2))
