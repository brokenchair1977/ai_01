# Memory as living tissue: growth, competition, pruning and stabilization (derivation, 12-11)
Brian: look at embryo spinal growth, young primate growth, and synaptic pruning; find a complete divergence on making memory last.
The Queen must orchestrate without clever programming, and everything goes through ELI's body. No runs here (rule 9): the test goes to the Mac.

## What biology does (textbook facts)
1. **Embryo spinal cord.** Position decides identity: gradients (Shh ventral, BMP/Wnt dorsal) set the neuron type. Growth cones follow
   attract/repel cues (netrin, slit, ephrins). Neurons are made in EXCESS: about half of spinal motor neurons die. Survival is
   competition for a LIMITED trophic factor (NGF/BDNF) that the TARGET returns only to the axons that drive it (the neurotrophic theory).
2. **Young primates.** A synapse burst: macaque cortex overshoots synapse density everywhere at once (Rakic), and human cortex peaks
   at ~1-3 years (Huttenlocher). Pruning then removes roughly 40% through adolescence.
3. **Pruning is a tissue process, not a program.** Weak or inactive synapses get tagged (complement C1q/C3) and microglia eat them.
   Active synapses show "don't eat me" (CD47). Use it or lose it.
4. **Closing.** Critical periods close by maturation: PV interneurons, perineuronal nets and myelin (Nogo receptor) stop rewiring.
5. **Adult memory is NEW STRUCTURE.** Learning grows new spines. Most adult spines are stable for months. A small fraction of the
   learning-made spines survive for life and track the memory (Yang, Pan & Gan 2009; Grutzendler 2002). The memory is WHICH
   CONNECTIONS EXIST, not a fine analog value.

## The divergence
Today ELI's memory is an analog weight on FIXED all-to-all wiring, and every loss we measured was overwriting by drift.
Life does not store fine values that drift. It stores a discrete, physical fact: this connection exists. That fact is grown,
competes, is pruned, then stabilized. Drift cannot change existence; only pruning can, and pruning stops when the period closes.

## The hardware mapping (the key)
The neurotrophic economy maps onto RAM exactly. **The limited trophic factor IS the RAM budget.**
- A contact = one entry in a sparse connection table (pre, post, small weight, store). Growth = append; death = free the slot.
- Queen = a dumb allocator with a CONSERVATION LAW: a fixed trophic pool per episode, split among contacts that earned it.
  She does not choose contacts. She only sets the pool size and the developmental schedule from genome genes
  (sprout rate, upkeep, close time), the way DNA sets timing but not which synapse wins.
- Microglia = a sweep that frees contacts whose store reached 0 (a tombstone = a free RAM slot).
- Myelin/PNN = after the close gene, survivors pay no upkeep: permanent, zero-cost structure. Our permanent lock, but now EARNED by competition.
- New learning = new sprouting (injury-induced sprouting is real biology), so it ADDS structure instead of overwriting.
  That solves revision without unlocking: the songbird pattern from Amaya.

## Laws (local, through the body)
- L1 sprout: each episode the body grows k candidate contacts at counter-rng sites. Weak; store = s0.
- L2 upkeep: each unstabilized contact pays u from its store each episode (metabolic cost).
- L3 trophic return: the TARGET returns factor to contacts that drove it in an episode whose state was PRESERVED.
  The pool is split among them, so they compete. On an ERASE, no return (and route (a) depression, as now).
- L4 prune: store 0 -> the contact is freed.
- L5 stabilize: store above a threshold for M episodes, or the genome close time -> upkeep 0 (myelinated).
- L6 reopen: an erase burst on a tile raises its sprout rate locally (injury sprouting); there is no global "learn now" switch.

## FLAG for Brian (not decided)
L3 reads "the state was preserved": the mirror of the erase, which is already accepted as a third factor. It is still world physics,
not a score, but it is closer to reward-like. Brian decides whether L3 is within "no reward".
Fallback if not: return trophic factor to coincidence alone (activity-dependent survival), with the erase as the only lesson.

## Test (small, RUN ON MAC after chat 14 OK)
The DCR world and the thermal stage 1/2 worlds; tiles start SPARSE (5% wiring).
- Arms: fixed-weight body (A32_off) | growth+prune+stabilize | growth without stabilize | growth with pool infinite (no competition = lesion).
- Measure:
  - D1000/D10000 retention;
  - relearning after a flip (revision);
  - the frozen thermal in-range;
  - live contacts and RAM bytes over time (the synapse overshoot-then-prune curve should appear on its own).
