# What stops biology forgetting, and what that means for ELI (derivation v0, iPad session, 12-11)

## Brian's question
Molecules turn over (the ship of Theseus), yet memories last a lifetime. There is no stuck "memory module". What keeps memories
alive, continuously fed, for as long as the organism lives? We do not mimic biology part for part; we take the FUNCTION.

## Why it matters now (measured, DCR v0 on the iPad body)
Every plastic arm lost its learned bias during 1000 background-only episodes (activity +.139 → −.001). Only "learning OFF in the delay"
kept it (+.170). Biology never switches learning off, yet keeps memories. So it must do something else.

## What biology does (established mechanisms; none is a stored object)
1. **The memory is a self-renewing loop, not a thing.** The stored state is held by a positive feedback that rebuilds itself on new parts:
   - CaMKII: a 12-subunit ring; active subunits phosphorylate their neighbours, and new subunits that swap in get switched on by the old
     ones (subunit exchange). The state outlives every molecule in it.
   - PKMζ with KIBRA: a persistently active kinase is captured at potentiated synapses. Each copy decays, but the complex keeps
     recruiting new copies at the same tagged synapses. Blocking it erases established memories (with caveats: other kinases can compensate).
   - CPEB: prion-like self-templating aggregates keep local protein synthesis on at the synapse.
   → FUNCTION: **bistability with self-repair.** A synapse sits in one of two stable states, and the state actively restores itself
     after a perturbation or a part replacement. Small noise cannot move it; only a strong, coincident event can flip it.
2. **Consolidation makes strong synapses LESS plastic (a cascade).** Each synapse has hidden internal states. Repeated reinforcement moves
   it deeper into states that change ever more rarely. New learning goes to the shallow states and old learning sits in the deep ones.
   Forgetting then follows a power law, not exponential erasure (cascade and multi-variable synapse models).
   → FUNCTION: **per-contact stability that grows with use.** Background updates are absorbed by the shallow variable; the deep variable
     changes only on persistent signal.
3. **Structural brakes.** Perineuronal nets mature around circuits and restrict plasticity; dissolving them reopens it and lets old
   fear memories be erased. Stable spines persist for months.
   → FUNCTION: **plasticity closes locally where the memory lives**, not globally.
4. **Replay re-feeds the memory (systems consolidation).** In quiet waking and sleep, the hippocampus replays recent patterns (sharp-wave
   ripples); disrupting them impairs memory. Reactivation rewrites the trace into cortex and keeps it in use. Neuromodulators set the
   mode: high acetylcholine while awake = encode; low during slow-wave sleep = consolidate.
   → FUNCTION: **the memory's own activity, re-run in a protected mode, re-strengthens its own contacts.** This is the literal
     "something continuously feeds it". The organism's metabolism powers it; the content comes from the memory itself, not a program.
5. **Interference control.** Sparse, separated codes (dentate gyrus pattern separation) mean new learning touches few of the old
   memory's synapses. Homeostatic scaling preserves the RATIOS between weights.

## Machine translation (cell-law properties, not modules: "no little programs" holds)
- M1 **Bistable contact** (from 1): each output contact's w is pulled by a slow term toward the nearer of two attractor levels
  (low / high), weaker than one learning event, stronger than background drift. Self-repair: a perturbed or re-born contact settles back.
- M2 **Cascade contact** (from 2): each contact carries a hidden integer depth d (0..D). Visible change Δw is scaled by 2^-d. A
  consistent same-sign push over a window deepens d; a reversal resets it. Background noise (sign-random) never deepens it.
- M3 **Input-count gate** (from 4's mode switch, and DCR rung 2's cnt3: running now) is the Queen's encode/protect mode.
- M4 **Replay re-feed** (from 4): needs recurrent or plastic projection contacts (Aster: the feed-forward body cannot replay). Next rung
  of the multi-tile body, not this neuron.

## Predictions (for DCR rung 3, to be pre-registered after rung 2 lands)
- M1 alone: D0 ≈ RG; retention near the act_off_delay ceiling, because background pushes are sub-threshold. Risk: slower reversals
  (old bodies, the age bench that rejected η×.75).
- M2 alone: retention between RG and the ceiling, with power-law-like decay over D 200 → 1000.
- M3 + M1 or M3 + M2: the best pair. The gate removes most background pushes, and the contact law absorbs the rest.
- Each arm with exact-count yoked twins, act_off_delay ceiling, birth probe, 256 fresh worlds, plus the age bench before anything ships.
