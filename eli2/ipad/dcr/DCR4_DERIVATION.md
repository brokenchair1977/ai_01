# DCR rung 4 derivation: slow state that changes only on COINCIDENCE (iPad session, 12-11). Not yet pre-registered.

## Why (rung 3 failed for a clear reason)
- The M1 latch moved w by 1 LSB per LP ticks toward a basin; the M2 cascade deepened on runs of same-sign changes. Both INTEGRATE
  whatever reaches the contact. In this body most pushes are one-signed (steady depression), so drift alone crosses basins (latch) or
  saturates depth (cascade). Learning and drift look the same to an integrator.
- Biology's lasting switches do not integrate drift. CaMKII and PKMζ are recruited by a strong calcium event that needs pre AND post
  activity together (plus a modulator for late consolidation: synaptic tagging and capture). Early change (E-LTP) decays within hours
  unless it is captured. That is two timescales, plus a coincidence gate between them.

## Law: TAG-AND-CAPTURE contact (cell law, not a module)
Each output contact has visible w = L[b] + f:
- b ∈ {0, 1}: the SLOW bit (level L0 = w0/2, L1 = 3·w0/2). This is the only state that would live on the SSD.
- f: the FAST deviation. Learning writes to f exactly as today's law writes to w (same dw, same counts). f decays toward 0 by
  f −= f >> τf every tick (the early trace fades unless captured).
- CAPTURE (b flips) only when |f| ≥ θ in the flip's direction (f > θ with b = 0 → b = 1; f < −θ with b = 1 → b = 0) AND, on that
  same tick, a COINCIDENCE: the contact's own layer cell spiked (pre) AND its output cell spiked (post). On a flip, f is re-based so
  w stays continuous (f ← f ∓ (L1 − L0)).
- Arm B (control, Rule 4 try both): the same law WITHOUT the coincidence condition (threshold only). If B ≈ A, coincidence does not
  matter here; if A ≫ B on retention, it does.

## Why it should work (and the honest risk)
- Background depression drives f negative, but f decays (τf), so steady small pushes saturate at ~push·2^τf. Choose θ above that
  level and drift can never capture. Learning bursts in the consequence window push f past θ quickly, and pre/post coincide exactly then.
- Risk: in background-only episodes the layer and output still fire (DCR v0: the activity gate opened 16.9k ticks in the delay), so
  coincidences happen in the background too. The protection then rests on θ vs drift saturation, not on coincidence. Arm B measures this.
- Risk (age bench): a captured contact reverses only by a fresh strong opposite event. That is good for memory, but may slow reversal.

## Genes and grid (to pre-register after the slow-layer replay finishes)
τf ∈ {4, 6} (f half-life ~11 / 44 ticks); θ ∈ {w0/4, w0/2}; arms A (coincidence) and B (threshold only), with and without the
activity gate → 16 rows, phase 1 S=64 fresh seeds; top 2 → phase 2 S=256 with exact-count twins (same law, random timing) + refs.
PASS as rung 3. Slow-layer write rate = b flips per episode, logged in the run itself this time (no replay needed).
