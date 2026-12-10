# ELI2 E2: the forever runtime (12-09). ONE organism (world tile s) lives continuously in RAM: blocks of trials, never reset.
# - Its world's meaning reshuffles every EPOCH blocks (the A/B lines are re-drawn), so a life never stops needing to learn.
# - Rolling atomic saves (write tmp, fsync, rename) every SAVE blocks. kill -9 loses only the blocks since the last save
#   (partial death). On restart it resumes from the save and, because every random draw is counter-based, the resumed life is
#   bit-identical to one that was never interrupted.
# - A heartbeat file each block; a KILL file stops it cleanly (save, then exit).
# - The real budget it was granted (CPU seconds per block, from the OS) is logged next to its in-program energy (events, bytes).
#   Nothing in the body reads either yet.
# Usage: python eli2_live.py RUN_DIR [blocks] [s]     (blocks 0 = forever)
import os, sys, json, time, hashlib, fcntl, numpy as np
import eli2_body as B

TR, EPOCH = 30, 20                                   # trials per block, blocks per world-meaning epoch
SAVE_S = float(os.environ.get('SAVE_S', 60)); SAVE_B = int(os.environ.get('SAVE_B', 2000));   # save on whichever comes first: SAVE_S seconds or SAVE_B blocks
LOGN = int(os.environ.get('LOGN', 1))                # log one line per LOGN blocks
SEED = 77_000_001
run = sys.argv[1]; nblk = int(sys.argv[2]) if len(sys.argv) > 2 else 0; s = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(run, exist_ok=True)
G, TH, PH, LUT = B.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'genome.npz'))
N, cue, bg = 25, B.Q32(.3), B.Q32(.02)
sf = os.path.join(run, 'state.npz')

def save(st, blk, epoch):
    tmp = os.path.join(run, 'state.tmp.npz')
    with open(tmp, 'wb') as fh:
        np.savez(fh, blk=blk, epoch=epoch, **st); fh.flush(); os.fsync(fh.fileno())
        if hasattr(fcntl, 'F_FULLFSYNC'): fcntl.fcntl(fh.fileno(), fcntl.F_FULLFSYNC)   # macOS: fsync alone doesn't reach the disk
    os.replace(tmp, sf)
    d = os.open(run, os.O_RDONLY); os.fsync(d); os.close(d)

def state_hash(st):
    return hashlib.sha256(b''.join(st[k].tobytes() for k in ('lines', 'Wc', 'w', 'U', 'sc'))).hexdigest()

if os.path.exists(sf):
    z = np.load(sf); st = {k: z[k].copy() for k in ('lines', 'Wc', 'w', 'U', 'sc')}; blk, epoch = int(z['blk']), int(z['epoch'])
    print(f'resumed at block {blk}, tick {st["sc"][5]}', flush=True)
else:
    lines, Wc, w, U, sc = B.birth(s, SEED, G, N, 0); st = dict(lines=lines, Wc=Wc, w=w, U=U, sc=sc); blk, epoch = 0, 0
    save(st, blk, epoch); print('born', flush=True)
log = open(os.path.join(run, 'life.jsonl'), 'a')
resp = np.zeros(TR, np.int64); types = np.zeros(TR, np.int64)
last_save = time.time(); agg = []
while nblk == 0 or blk < nblk:
    if os.path.exists(os.path.join(run, 'KILL')):
        save(st, blk, epoch); print('KILL file: saved and stopped', flush=True); break
    if blk > 0 and blk % EPOCH == 0 and blk // EPOCH != epoch:          # the world's meaning reshuffles
        epoch = blk // EPOCH; st['lines'] = B.birth(s, SEED, G, N, epoch)[0]
    c0, w0, e0, t0 = time.process_time(), time.time(), int(st['sc'][6]), int(st['sc'][7])
    B.trials(s, SEED, G, TH, PH, LUT, N, cue, bg, 0, 0, 0, TR, 0, 1, st['lines'], st['Wc'], st['w'], st['U'], st['sc'], resp, types)
    blk += 1
    m = [float(resp[types == j].mean()) if (types == j).any() else 0. for j in range(3)]
    neg = s % 2 == 0; fed = [0, 1] if neg else [2]; unfed = [2] if neg else [0, 1]
    d = min(m[j] for j in fed) - max(m[j] for j in unfed)
    rec = dict(blk=blk, epoch=epoch, tick=int(st['sc'][5]), m=[round(x, 2) for x in m], d=round(d, 2), ok=d >= 1,
               events=int(st['sc'][6]) - e0, bytes=int(st['sc'][7]) - t0, cpu_s=round(time.process_time() - c0, 4),
               wall_s=round(time.time() - w0, 4), wmean=round(float(st['w'].mean()) / 65536, 4))
    agg.append(rec)
    if len(agg) >= LOGN:
        out = dict(agg[-1]); out.update(blocks=len(agg), ok_frac=round(sum(r['ok'] for r in agg) / len(agg), 3),
                                       events=sum(r['events'] for r in agg), bytes=sum(r['bytes'] for r in agg),
                                       cpu_s=round(sum(r['cpu_s'] for r in agg), 3), wall_s=round(sum(r['wall_s'] for r in agg), 3))
        log.write(json.dumps(out) + '\n'); log.flush(); agg = []
        with open(os.path.join(run, 'heartbeat'), 'w') as fh: fh.write(f'{time.time():.0f} {blk} {rec["tick"]}\n')
    if time.time() - last_save >= SAVE_S or blk % SAVE_B == 0: save(st, blk, epoch); last_save = time.time()
save(st, blk, epoch); print('stopped at block', blk, 'state', state_hash(st), flush=True)
