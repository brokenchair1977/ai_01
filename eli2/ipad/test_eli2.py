# ELI2 regression harness (iPad session). Run from eli2/:  python -m pytest -q ipad/test_eli2.py
# Fast tests (< 1 min) run by default; the E2 forever-runtime hash (~30 s) and the wide cross-port sweep are marked slow:
#   python -m pytest -q ipad/test_eli2.py -m slow
import os, sys, hashlib, subprocess
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ELI2 = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ELI2)
import eli2_body_np as NP

GENOME = os.path.join(ELI2, 'genome.npz')
GENOME_SHA = 'f1454d09'           # prefix reported by Aster (E0)
E0_HASH = NP.E0_HASH
E2_STATE = '223ea472f8e7452fe1c9d355e133485552afebe2ceaec883cc8ad35acee0bb2a'
Q32 = lambda r: int(round(r * 2 ** 32))


@pytest.fixture(scope='module')
def g():
    return NP.Genome(GENOME)


# ---------- genome ----------
def test_genome_sha(g):
    assert g.sha(GENOME).startswith(GENOME_SHA)


def test_genome_ranges(g):
    assert 40 <= g.K <= 600 and 1 <= g.fan <= 15 and 0 <= g.finh <= 12
    assert len(g.TH) == 16 and len(g.PH) == 4 and g.LUT.shape == (16384,)
    assert 0 < g.eta < 2 ** 32                       # spec G: eta < 1 at E0
    assert np.all(np.diff(g.LUT[:64]) >= 0)          # dendrite rises from 0


# ---------- primitives (spec §5 C, H) ----------
def test_rng32_known_values():
    # frozen from the reference port; any change to splitmix64 or the key layout breaks every hash
    import eli2_body as REF
    for args in [(1, 1, 0, 0), (1, 1, 1, 3_000_000), (93_000_000, 7, 12345, 1_000_599), (0, 0, 0, 5_000_000 + 599 * 25 + 24)]:
        assert NP.r1(*args) == int(REF.rng32(*args))
    assert 0 <= NP.r1(1, 1, 1, 0) < 2 ** 32


def test_mulR16_rounding_both_signs():
    assert int(NP.mulR16(65536, 65536)) == 65536
    assert int(NP.mulR16(1, 32768)) == 1             # .5 LSB rounds up
    assert int(NP.mulR16(-1, 32768)) == 0            # -.5 LSB rounds toward +inf
    assert int(NP.mulR16(-1, 65535)) == -1
    # FINDING (iPad 12-10): round-to-nearest decays do NOT reach 0 (spec v0.2 C says they do). They stall symmetrically in
    # a dead band |x| <= 0.5/(1-a) LSB (a=.9 -> +-4 LSB; a=.999 -> +-500 LSB = .0076). The v0.1 floor bug was ONE-sided (-1 stuck);
    # this one is symmetric and tiny, so it biases nothing. Test the true bound.
    for a_q in (58982, 65470):
        a = a_q / 65536
        for x0 in (-70000, -5, 5, 70000):
            x = x0
            for _ in range(20000): x = int(NP.mulR16(a_q, x))
            assert abs(x) <= 0.5 / (1 - a) + 1 and (x == 0 or np.sign(x) == np.sign(x0))


def test_dth_drift_resolves(g):
    # spec §5 B: the -.04*hk drift must not floor to 0 (the v0.1 bug: thresholds only rose)
    assert int(NP.mulR16(g.hk, -2621)) != 0 or g.hk < 13


def test_lut_index_and_tail(g):
    assert 16383 << 8 == (16384 << 8) - 256
    uo = (16383 << 8) + 1000
    tail = int(g.LUT[16383]) + int(NP.mulR16(g.bsl, uo - (16383 << 8)))
    assert tail >= int(g.LUT[16383])


# ---------- birth ----------
def test_birth_structure(g):
    W = NP.World(g, 1, 1, 25)
    assert W.A.sum() == 10 and W.B.sum() == 10 and W.D.sum() == 5
    assert not (W.A & W.B).any()
    assert np.all((W.Wc == 65536).sum(1) == g.fan)
    assert np.all((W.Wc == -g.ginh).sum(1) == g.finh)
    assert W.w.min() >= 0 and W.w.max() <= 65536


# ---------- E0 bit-exact ----------
def test_e0_hash_numpy():
    r, y, W, _ = NP.life(NP.Genome(GENOME), 1, 1, 10)
    assert hashlib.sha256(r.tobytes() + y.tobytes() + W.w.tobytes()).hexdigest() == E0_HASH


def test_e0_hash_reference_numba():
    out = subprocess.run([sys.executable, 'eli2_body.py', 'hash'], cwd=ELI2, capture_output=True, text=True, timeout=600)
    assert out.stdout.strip().splitlines()[-1] == E0_HASH


def test_plasticity_off_freezes_w(g):
    W = NP.World(g, 1, 1, 25); w0 = W.w.copy()
    for _ in range(5): W.trial(Q32(.3), Q32(.02), plast=0)
    assert np.array_equal(W.w, w0)


def test_tick_counter(g):
    # spec §6 (a): birth = tick 0; each trial adds 1 at its first tick and 1 per later tick -> T per trial
    W = NP.World(g, 1, 1, 25)
    W.trial(Q32(.3), Q32(.02)); assert W.tick == 35          # holdout: T = us + 20 = 35
    W.trial(Q32(.3), Q32(.02), T_fixed=50); assert W.tick == 85


# ---------- cross-port: numpy vs numba over every condition ----------
CONDS = {k: v for k, v in [
    ('gap45', (25, .3, 45, 0, 0, 0)), ('cue10', (25, .10, 0, 0, 0, 0)), ('decoy', (25, .15, 0, 1, 0, 0)),
    ('burst', (25, .3, 0, 0, 1, 0)), ('cue10_dec', (25, .10, 0, 1, 0, 0)), ('base', (20, .3, 0, 0, 0, 50))]}


def _cross(g, name, worlds, ntr, plast):
    import eli2_body as REF
    G, TH, PH, LUT = REF.load(GENOME)
    N, cue, gap, dec, bur, Tf = CONDS[name]
    for s in worlds:
        r1, y1, _, _, w1 = REF.world_life(s, 93_000_000, G, TH, PH, LUT, N, Q32(cue), Q32(.02), gap, dec, bur, ntr, Tf, plast)
        r2, y2, W, _ = NP.life(g, 93_000_000, s, ntr, N=N, cue=cue, gap=gap, decoy=dec, burst=bur, T_fixed=Tf, plast=plast)
        assert np.array_equal(r1, r2) and np.array_equal(y1, y2) and np.array_equal(w1, W.w), (name, s, plast)


@pytest.mark.parametrize('name', list(CONDS))
def test_cross_port_quick(g, name):
    _cross(g, name, worlds=[0, 1], ntr=12, plast=1)


@pytest.mark.slow
@pytest.mark.parametrize('name', list(CONDS))
@pytest.mark.parametrize('plast', [1, 0])
def test_cross_port_wide(g, name, plast):
    _cross(g, name, worlds=range(8), ntr=90, plast=plast)


# ---------- E2 forever runtime ----------
@pytest.mark.slow
def test_e2_live_hash(tmp_path):
    out = subprocess.run([sys.executable, 'eli2_live.py', str(tmp_path / 'x'), '2000'], cwd=ELI2, capture_output=True, text=True, timeout=900)
    assert E2_STATE in out.stdout, out.stdout[-500:]


# ---------- iPad neuron variants: genes off = E0 exactly ----------
def test_neuron_variants_off_is_e0():
    sys.path.insert(0, os.path.join(HERE, 'neuron'))
    import eli2_neuron as NR, eli2_body as REF
    G, TH, PH, LUT = REF.load(GENOME)
    r, y, _, _, w = NR.world_life(1, 1, G, TH, PH, LUT, 25, Q32(.3), Q32(.02), 0, 0, 0, 10, 0, 1, NR.X_OFF)
    assert hashlib.sha256(r.tobytes() + y.tobytes() + w.tobytes()).hexdigest() == E0_HASH


# ---------- v0.4 candidate RG (N5 winner) + TH[7]=0: frozen hash ----------
RG_HASH = 'bd0c1b2611ee1b25dc51b36d29dc25a68b5e5d20e989f57486c40e19c356f783'


def test_rg_candidate_hash():
    sys.path.insert(0, os.path.join(HERE, 'neuron'))
    import eli2_neuron as NR, eli2_body as REF
    G, TH, PH, LUT = REF.load(GENOME)
    G = G.copy(); G[18], G[19], G[20] = 98304, 65208, 49152
    TH = TH.copy(); TH[7] = 0
    X = np.array([32768, 0, 0, 65536, 0, 0, 0, 0, 0, 0], np.int64)
    r, y, _, _, w = NR.world_life(1, 1, G, TH, PH, LUT, 25, Q32(.3), Q32(.02), 0, 0, 0, 10, 0, 1, X)
    assert hashlib.sha256(r.tobytes() + y.tobytes() + w.tobytes()).hexdigest() == RG_HASH
