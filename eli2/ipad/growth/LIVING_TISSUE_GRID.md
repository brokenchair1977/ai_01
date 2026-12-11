# LIVING TISSUE test: FROZEN GRID (12-11). The Mac builds the code against this file; Aster runs it big. Laws: LIVING_TISSUE_DERIVATION.md.
Integer Q16, counter rng, bit-exact. Base body = dcr_body.py with route (a) S32 and the fast layer OFF (the DCR5 winner).
OFF-SWITCH CHECK FIRST: with growth off and full wiring, the new code must be bit-exact to dcr_body (dcr_check 6/6, dcr5_check 8/8).

## Contact table (per tile: 600 cells -> 2 outputs; 1200 possible contacts)
Entry = (pre k, post j, w Q16, store, stable bit). Start SPARSE: 5% of the 1200 sites live (counter-rng chosen), w = w0, store = s0.
- L1 sprout: each episode k_sp = 6 candidate sites (counter rng, dead sites only) become live with w = w0, store = s0 = 8.
- L2 upkeep: each live, unstable contact pays u = 1 from its store per episode.
- L3 trophic return (pool P = 24 units per episode, split equally among eligible contacts, integer remainder to the lowest index):
  - arm PRES: eligible = contacts with elg > 0 (pre AND post spiked, t<25) on the CHOSEN output, in an episode whose state was PRESERVED.
  - arm COIN (fallback, no "preserved" read): eligible = all contacts with elg > 0 (either output). On an ERASE, contacts with elg > 0
    on the chosen output LOSE 2 store (trophic loss) on top of route (a)'s depression.
- L4 prune: store <= 0 -> the contact dies; the site frees (it can re-sprout later).
- L5 stabilize: store >= 32 for 50 consecutive episodes -> stable (upkeep 0, never pruned, w still writable by route (a) only).
- L6 injury sprouting: a tile's sprout rate becomes 4 x k_sp for 20 episodes after any episode with an erase while >= 3 of the last 10
  episodes were erases.
- Store is capped at 64.

## Arms (each with S=32 worlds, seeds 138M; phase 2 S=256, seeds 139M for any passing arm and its lesions)
1. FIXED: full wiring, no growth (A32_off reference).
2. GROW_PRES: L1-L6 with L3 = PRES.
3. GROW_COIN: L1-L6 with L3 = COIN (fallback).
4. LESION no-stabilize: GROW_* without L5.
5. LESION no-competition: GROW_* with pool P = infinite (every eligible contact gets +2).
6. LESION no-injury: GROW_* without L6.

## Worlds
- W1: DCR (as DCR5).
  - Train 1000 episodes, then delays from the D0 state: quiet D1000 and D10000; noisy p .05 and .20 at D10000.
  - FLIP test: the preserving output swaps; 1000 more training episodes, then probe the new item (revision) AND the old-context retention.
- W2: thermal stage 1 (thermo_run.py plant): in-range over the last 200 steps; frozen probe D1000.

## Logged per world
- live contacts, stable contacts, and RAM bytes (live x 8 B) every 50 episodes: the overshoot-then-prune curve;
- sprouts, prunes and erases.

## PASS (pre-registered), per GROW arm
1. W1 D10000 quiet >= +.40 AND noisy p .05 >= +.40.
2. FLIP relearn >= FIXED's flip relearn - .05.
3. W2 in-range >= .90.
4. Its no-competition lesion is worse on (1) or (2) by >= .10, so competition is doing the work.

WINNER = the passing GROW arm with the highest W1 D10000. If GROW_PRES passes and GROW_COIN fails, the run waits for Brian's L3 ruling;
if both pass, COIN moves on (no ruling needed).

## v1 note (12-11, after the Mac's 1-world read): my constants were wrong
Pool 24 split over ~tens of eligible contacts gives about 0 per contact per episode, at or below upkeep 1, so the store never reaches 32
and STABLE = 0 in every arm. GROW decays to -.10; FIXED stays perfect. v1 still runs in full on Aster for the record.
v2 is OK'd from the grid owner. Tag-and-capture stabilization (Frey & Morris 1997) is biologically faithful. Conditions:
- constants are picked on SMOKE seeds only (not 138M/139M);
- the v2 grid is frozen in git BEFORE its full run;
- all arms and lesions are kept, the no-competition lesion included, together with the PASS rules above;
- the pool stays FINITE (a conservation law).
