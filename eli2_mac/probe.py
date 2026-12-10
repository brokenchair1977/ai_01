# ELI2 E1 (Mac piece): machine probe. Reads what this machine IS (no Queen process: the body's tiles read this file at birth).
# Reports per-cluster cores + caches, RAM, page size, memory pressure, and measured costs: sequential bandwidth, random-access
# latency, and integer event throughput (scatter-add of int8 contacts) on CPU vs GPU/unified (MPS), per byte touched.
# Usage: python probe.py [out.json]
import json, os, subprocess, sys, time, platform
import numpy as np

def sysctl(k):
    try: return subprocess.run(['sysctl', '-n', k], capture_output=True, text=True).stdout.strip()
    except Exception: return None

def clusters():
    out = []; i = 0
    while True:
        n = sysctl(f'hw.perflevel{i}.physicalcpu')
        if not n: break
        out.append(dict(level=i, name=sysctl(f'hw.perflevel{i}.name'), cores=int(n), l2=int(sysctl(f'hw.perflevel{i}.l2cachesize') or 0),
                        cores_per_l2=int(sysctl(f'hw.perflevel{i}.cpusperl2') or 0)))
        i += 1
    return out

def mem_pressure():
    try:
        s = subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True).stdout
        return s.strip().splitlines()[-1]
    except Exception: return None

def bandwidth(mb=512):
    a = np.ones(mb * 2**20 // 8); b = np.empty_like(a); t = time.perf_counter()
    for _ in range(5): np.copyto(b, a)
    return round(5 * 2 * a.nbytes / (time.perf_counter() - t) / 1e9, 1)       # GB/s read+write

def latency(mb=256, n=2_000_000):
    rng = np.random.default_rng(0); idx = rng.integers(0, mb * 2**20 // 4, n); a = np.zeros(mb * 2**20 // 4, np.int32)
    t = time.perf_counter(); a[idx].sum(); dt = time.perf_counter() - t
    return round(dt / n * 1e9, 2)                                                 # ns per random 4-byte read (gather, not pointer chase)

def events_cpu(units, fan=11, ev=200_000):
    rng = np.random.default_rng(1); post = rng.integers(0, units, (units, fan), dtype=np.int32); w = rng.integers(0, 127, (units, fan), dtype=np.int8)
    q = np.zeros(units, np.int32); src = rng.integers(0, units, ev)
    t = time.perf_counter(); np.add.at(q, post[src].ravel(), w[src].ravel().astype(np.int32)); dt = time.perf_counter() - t
    touched = ev * fan * (4 + 1 + 4)
    return dict(units=units, events_per_s=round(ev / dt), contacts_per_s=round(ev * fan / dt), bytes_per_event=fan * 9, ns_per_byte=round(dt / touched * 1e9, 3))

def events_mps(units, fan=11, ev=200_000):
    try:
        import torch
        if not torch.backends.mps.is_available(): return None
        d = torch.device('mps'); g = torch.Generator().manual_seed(1)
        post = torch.randint(0, units, (units, fan), generator=g).to(d); w = torch.randint(0, 127, (units, fan), generator=g, dtype=torch.int32).to(d)
        src = torch.randint(0, units, (ev,), generator=g).to(d); q = torch.zeros(units, dtype=torch.int32, device=d)
        q.index_add_(0, post[src].flatten(), w[src].flatten()); torch.mps.synchronize()
        t = time.perf_counter(); q.index_add_(0, post[src].flatten(), w[src].flatten()); torch.mps.synchronize(); dt = time.perf_counter() - t
        return dict(units=units, events_per_s=round(ev / dt), contacts_per_s=round(ev * fan / dt), ns_per_byte=round(dt / (ev * fan * 9) * 1e9, 3))
    except Exception as e: return dict(error=str(e)[:200])

if __name__ == '__main__':
    r = dict(host=platform.node(), machine=platform.machine(), os=platform.platform(), cpu=sysctl('machdep.cpu.brand_string'),
             ncpu=int(sysctl('hw.ncpu')), ram_bytes=int(sysctl('hw.memsize')), page=int(sysctl('hw.pagesize')),
             cacheline=int(sysctl('hw.cachelinesize')), l1d=int(sysctl('hw.l1dcachesize')), clusters=clusters(),
             unified_memory=platform.machine() == 'arm64', mem_pressure=mem_pressure())
    r['bandwidth_GBps'] = bandwidth(); r['rand_read_ns'] = latency()
    r['events'] = {}
    for units in (10_000, 100_000, 1_000_000, 10_000_000):
        r['events'][units] = dict(cpu=events_cpu(units), mps=events_mps(units)); print(units, json.dumps(r['events'][units]), flush=True)
    json.dump(r, open(sys.argv[1] if len(sys.argv) > 1 else 'probe_mac.json', 'w'), indent=1); print(json.dumps({k: v for k, v in r.items() if k != 'events'}))
