# ELI BIG LIFE (chat 14, 12-11). One continuous life on Aster's GPU + a BABY ROOM web page (box in a box).
# Inner box: the body (body.py) only ever receives word-organ lines and only ever emits line expectations.
# Outer box: this process reads the LIBRARY (TinyStories, child-level English; the LLM/text world is never ELI's body)
# word by word and lets the body hear -> expect -> the next word arrives -> local surprise. When someone talks in the
# baby room, reading pauses: their words are heard the same way (ELI learns from them), then ELI answers by expecting,
# saying the word that best matches its own line expectations, and hearing itself (no learning while it speaks).
# Usage: python life.py <life_dir>   env K (cells), KW, POOLPC, PORT. KILL file in life_dir = save and stop.
import os, sys, re, json, time, threading, numpy as np, torch
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from body import Body
from organ import tokens
LD = sys.argv[1]; os.makedirs(LD, exist_ok=True)
K, KW, POOLPC, PORT = int(os.environ.get('K', 1_000_000)), int(os.environ.get('KW', 1024)), int(os.environ.get('POOLPC', 4)), int(os.environ.get('PORT', 8090))
MAXS = int(os.environ.get('MAXS', 0)); LOGS = int(os.environ.get('LOGS', 20000)); SAVE_S = int(os.environ.get('SAVE_S', 7200))
LIB = os.path.join(HERE, '..', 'hybrid', 'data', 'TinyStories-train.txt')
Z = np.load(os.path.join(HERE, 'organ.npz')); WORDS = list(Z['words']); IX = {w: i for i, w in enumerate(WORDS)}
ON = torch.tensor(Z['on'].astype(np.int64), device='cuda'); SAY = torch.tensor(Z['say'].astype(np.int64), device='cuda'); L = 1024
CS = torch.zeros((len(SAY), L), device='cuda'); CS[torch.arange(len(SAY), device='cuda')[:, None], ON[SAY]] = 1
SAYPOS = {int(v): i for i, v in enumerate(Z['say'])}
def lines(i): v = torch.zeros(L, dtype=torch.bool, device='cuda'); v[ON[i]] = True; return v
def rank(p, tgt):                    # where the true next word ranks among SAY words (measurement only, never fed to ELI)
    p = p.clamp(.02, .98); sc = CS @ (torch.log(p) - torch.log1p(-p))
    return int((sc > sc[SAYPOS[tgt]]).sum())
def best(p, ban):
    p = p.clamp(.02, .98); sc = CS @ (torch.log(p) - torch.log1p(-p))
    if ban is not None and ban in SAYPOS: sc[SAYPOS[ban]] = -1e9
    return int(SAY[int(sc.argmax())])
B = Body(K=K, KW=KW, POOLPC=POOLPC); SP = os.path.join(LD, 'state.pt'); pos = 0; ppos = 0; OLDB = 0; t_life = 0.0
if os.path.exists(SP):
    d = torch.load(SP, map_location='cpu', mmap=True); B.load(d); pos = int(d['pos']); ppos = int(d['lno']) if 'lno' in d else 0; OLDB = int(d['lpos']) if 'lpos' in d else int(d['oldb']) if 'oldb' in d else 0; t_life = float(d['t_life']); del d; torch.cuda.empty_cache()
LOCK = threading.Lock(); NOW = dict(reading='', thought=[], acc1=None, acc5=None, steps=B.ep, tokens_read=0, live=None, stable=None)
def save():
    d = B.state(); d['pos'] = torch.tensor(pos); d['lno'] = torch.tensor(lno); d['oldb'] = torch.tensor(OLDB); d['t_life'] = torch.tensor(t_life + time.time() - T0)
    torch.save(d, SP + '.tmp'); os.replace(SP + '.tmp', SP)
PROBES = json.load(open(os.path.join(HERE, 'probes.json'))); PROBE_EVERY = int(os.environ.get('PROBE_EVERY', 100000))
def probe():                         # measurement only: prompt words heard from a clean context (no learning), rank of the held-out word
    keep = (B.x.clone(), B.tr.clone(), B.lt.clone()); res = {}
    for nm, items in PROBES.items():
        h1 = h5 = n = 0
        for pr, tg, li in items:
            if nm == 'seen' and li >= lno: continue
            if nm == 'unseen' and li < OLDREACH: continue          # lines read under the old file may have taught it
            ws = [IX[t] for t in tokens(pr) if t in IX]
            if not ws or tg not in IX or IX[tg] not in SAYPOS: continue
            B.x.zero_(); B.tr.zero_(); B.lt.zero_()
            for w in ws: p = B.hear(lines(w))
            rk = rank(p, IX[tg]); h1 += rk == 0; h5 += rk < 5; n += 1
        res[nm + '_top1'] = round(h1 / max(n, 1), 3); res[nm + '_top5'] = round(h5 / max(n, 1), 3)
    B.x.copy_(keep[0]); B.tr.copy_(keep[1]); B.lt.copy_(keep[2]); return res
def talk(text):                      # someone in the baby room speaks; ELI hears and learns, then answers
    ws = [IX[t] for t in tokens(text) if t in IX]
    if not ws: return dict(heard=[], reply='')
    with LOCK:
        for a, b in zip(ws, ws[1:]): B.hear(lines(a)); B.learn(lines(b))
        p = B.hear(lines(ws[-1])); out = []; last = ws[-1]
        for _ in range(16):
            w = best(p, last); out.append(WORDS[w]); last = w
            if WORDS[w] == '.': break
            p = B.hear(lines(w))
    rec = dict(t=time.time(), heard=[WORDS[i] for i in ws], reply=' '.join(out))
    with open(os.path.join(LD, 'chat.jsonl'), 'a') as f: f.write(json.dumps(rec) + '\n')
    return rec
PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1"><title>ELI baby room</title>
<style>body{font-family:system-ui;max-width:760px;margin:auto;padding:12px;background:#f7f5ef}#log div{margin:6px 0}.you{color:#225}.eli{color:#262;font-weight:600}
#st{font-size:13px;color:#555;white-space:pre-wrap;background:#fff;padding:8px;border-radius:6px}input{width:78%;font-size:16px;padding:6px}button{font-size:16px}</style></head>
<body><h2>ELI baby room</h2><div id=st>...</div><div id=log></div><input id=t placeholder="talk to ELI"><button onclick=go()>say</button>
<script>
async function go(){const t=document.getElementById('t');const v=t.value;t.value='';if(!v)return;
const r=await (await fetch('say',{method:'POST',body:JSON.stringify({text:v})})).json();
const l=document.getElementById('log');l.innerHTML='<div class=you>you: '+v+'</div><div class=eli>ELI: '+(r.reply||'...')+'</div>'+l.innerHTML}
document.getElementById('t').addEventListener('keydown',e=>{if(e.key=='Enter')go()});
async function st(){try{const s=await (await fetch('status')).json();document.getElementById('st').textContent=
'steps '+s.steps+' | words read '+s.tokens_read+' | next-word top-1 '+s.acc1+'  top-5 '+s.acc5+' | live '+s.live+' stable '+s.stable+
'\\nconcept tests (taught / never taught): '+JSON.stringify(s.probe||{})+'\\nparent: '+(s.parent||'')+'\\nreading: '+s.reading+'\\nELI expected -> heard: '+s.thought.join('  ')}catch(e){}}
st();setInterval(st,3000);
</script></body></html>"""
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, ctype):
        b = body.encode(); self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split('?')[0].rstrip('/').split('/')[-1]
        if p == 'status': self._send(200, json.dumps(NOW), 'application/json')
        else: self._send(200, PAGE, 'text/html')
    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0)); q = json.loads(self.rfile.read(n) or b'{}')
        self._send(200, json.dumps(talk(str(q.get('text', ''))[:500])), 'application/json')
threading.Thread(target=ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever, daemon=True).start()
T0 = time.time(); ts = T0; log = open(os.path.join(LD, 'life.jsonl'), 'a'); f = open(LIB, 'rb'); f.seek(pos); pf = open(os.path.join(HERE, os.environ.get('LESSONS', 'lessons.txt')), 'rb'); nline = 0
OFF = np.cumsum([0] + [len(l) for l in open(os.path.join(HERE, os.environ.get('LESSONS', 'lessons.txt')), 'rb')]); lno = ppos
OLDREACH = int(np.searchsorted(OFF, OLDB, 'right'))
RNG = np.random.default_rng(B.ep); REPLAY = float(os.environ.get('REPLAY', 0.5))
PEVERY = int(os.environ.get('PEVERY', 2))
r1 = r5 = rn = 0; prev = None; recent = []; th = []
while not os.path.exists(os.path.join(LD, 'KILL')) and not (MAXS and B.ep >= MAXS):
    nline += 1
    if PEVERY and nline % PEVERY == 0:                 # the PARENT explains a word (common words first), then back to the stories
        if lno > 0 and RNG.random() < REPLAY:          # the parent repeats an earlier lesson (spaced repetition by the world)
            j = int(lno * RNG.random() ** 2); pf.seek(int(OFF[j])); raw = pf.readline(); pf.seek(int(OFF[lno]))
        else:
            if lno >= len(OFF) - 1: lno = 0
            pf.seek(int(OFF[lno])); raw = pf.readline(); lno += 1
        NOW['parent'] = raw.decode('utf8', 'ignore')[:160]; NOW['lessons_reached'] = lno
    else:
        raw = f.readline()
        if not raw: f.seek(0); pos = 0; continue
        pos = f.tell()
    ws = [IX[t] for t in tokens(raw.decode('utf8', 'ignore')) if t in IX]
    if not ws: continue
    recent = (recent + [WORDS[i] for i in ws])[-24:]
    with LOCK:
        for w in ws:
            if prev is not None:
                p = B.hear(lines(prev))
                if B.ep % 8 == 0 and w in SAYPOS:
                    rk = rank(p, w); r1 += rk == 0; r5 += rk < 5; rn += 1
                    if B.ep % 64 == 0: th = (th + [WORDS[best(p, None)] + '->' + WORDS[w]])[-8:]
                B.learn(lines(w))
                if B.ep % LOGS == 0:
                    rec = dict(acc1=round(r1 / max(rn, 1), 4), acc5=round(r5 / max(rn, 1), 4), sec=round(time.time() - T0, 1), **B.stats)
                    if B.ep % (LOGS * 10) == 0: rec['live'], rec['stable'] = B.census()
                    if B.ep % PROBE_EVERY == 0: rec.update(probe()); NOW['probe'] = {k: rec[k] for k in rec if 'top' in k and ('seen' in k)}
                    log.write(json.dumps(rec) + '\n'); log.flush()
                    NOW.update(acc1=rec['acc1'], acc5=rec['acc5'], **({'live': rec['live'], 'stable': rec['stable']} if 'live' in rec else {})); r1 = r5 = rn = 0
            prev = w
    NOW.update(reading=' '.join(recent), thought=th, steps=B.ep, tokens_read=B.stats['steps'])
    if time.time() - ts > SAVE_S:
        with LOCK: save()
        ts = time.time()
with LOCK: save()
log.write(json.dumps(dict(stopped=B.ep)) + '\n')
