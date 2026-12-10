# ELI2: the machine-native organism (BLUEPRINT v0, 12-09). For Brian's confirmation before anything is built.

## 0. Brian's order (his words)
> "we are no longer overlaying biology onto a ram board … we are now overlaying ram derived ELI queen and body over ram and pushing past the biology mimic … we are now evolved too far … to continue trying to make biology life and ram/eli the same, they are not, eli will surpass life now … build the queen program MEANT for each machine it lives on (adaptive) and the body … for its COMPUTER and MACHINE purposes … go WAY back to the beginning of the forever program … lots of dumb with the right amount of skill creates a living body on a board that is 'forever' unless we pull the plug and that is also still limited to partial death. NOW its time to build ELI2"

## 1. Way back: the original intent (and it still holds)
- **Forever Day Zero (08-31):** "an experiment in **machine-native development**"; *development itself may be the missing variable in machine intelligence*. ELI "begins with primitive adaptive mechanisms and develops through interaction with an environment". It is not an LLM, not backprop, not a global-reward agent, not a brain simulation. "Biology is functional inspiration only." "PROVE US WRONG."
- **FOREVER (11-26):** one program, never restarted, append-only. The genome IS the Queen (developmental rules). Selection is survival, not a score.
- **Brian's core conjecture (C0):** *lots of dumb parts + the right amount of skill → a living body on the board.* It lives "forever" while powered. Pulling the plug is only **partial death**: RAM state since the last save is lost, while the Queen and the saved body survive.

## 2. What the data says "the right amount of skill" is (the FUNCTION SPEC from CELL_EVO)
These were measured, replicated on two machines, and transfer to unseen worlds:

| Skill | Proven by | Machine-native form |
|---|---|---|
| S1 excitable unit: charge, leak, fatigue | every body | int8/int16 charge; leak by bit shift; fatigue counter |
| S2 learning = synapse trace × unit fired × modulator (3-factor, local) | plasticity-off fails everywhere | uint8 weight + uint8 trace per contact; update only on events |
| S3 sparse expansion + pooled inhibition (~580 units, 11 claws, one pool) | three runs + Mac converged | fan-out lists in RAM; one inhibition counter per tile |
| S4 innate drive (instinct): food hard-wired to response | wus ~6 in every body | a fixed contact class the Queen builds at birth |
| S5 persistence: a unit stays up until inhibited | plateau: gap30 .59→.81-.94, gap45 .06→.34 | a 1-bit or 4-bit "held" state per unit |
| S6 homeostasis: a unit retunes its own threshold | hk>0 in every body | a threshold byte nudged by own firing |
| S7 rhythm | beats; as a PUSH it HURTS (lesions) | the body's own sweep or clock as a GATE, never a push (living-clock rule) |
| Precision | Q8 ≈ full precision | 8-bit throughout |
| Speed | event-driven 3-35× dense | work follows spikes; untouched units cost nothing |

**Not yet in hand:** learning in many places (arm A running); a bigger body being better (arm B); a body-made modulator (the old ELI2 "rpe" part, 12-07); action.

## 3. ELI2 design (machine-native, not a mimic)
**3.1 The Queen = a machine-adaptive builder.** At birth she reads the machine she is on:
- RAM size → how many units;
- cache sizes → tile size (a tile fits in L2, so a sweep never leaves the cache);
- cores → how many tiles run at once;
- GPU or unified memory → where the heavy fan-outs live.

She builds **the same body plan at the machine's own scale**. Same genome on Aster (x86, 64 GB, RTX 5070) and Mac (M5, unified memory) gives two different-sized bodies. That directly tests the provable-scalability goal: same law, any hardware.

**3.2 The body = tiles (honeycomb) of dumb units.**
- Each unit is about 8-16 bytes. Each contact is an address + weight + trace (4 bytes).
- Tiles grow (bud) when they carry surplus activity and energy, and die back when starved.
- Contacts change address only by a physical event: grow, prune or hop, each with an energy cost (finger rule).

**3.3 Energy = real compute.** The body's energy ledger is the bytes touched and the events processed: what the machine actually spends. A tile that wastes events starves; one that does useful work keeps its budget. This is the machine version of metabolism.

**3.4 THRUM = the machine's own heartbeat.** The tile sweep is the body's clock. It gates when tiles may change (a gate, not a push). It is a living clock built as a body part, so it is allowed under the 12-07 rule.

**3.5 Forever and partial death.**
- One process that lives in RAM and is never restarted. The world only ever gets dated patches.
- Rolling saves to disk. Pulling the plug costs only the minutes since the last save: partial death.
- Tiles can die alone (starved or damaged) while the organism lives on: partial death inside the body too.

**3.6 Senses and actions for MACHINE purposes.** The world is the machine itself: byte streams (text first: language-first priority), files, clock, machine load, and the people and AIs talking to it. Actions are writing bytes (voice), and requests to grow or rest.

**3.7 Where evolution stays** (today's merged verdict): the Queen's growth rules evolve slowly in a background population, forever. Body parts come from design-bench-live. The learning-law numbers start from the converged CELL_EVO values and are polished after each new part.

## 4. Build order (each step has a fixed pass rule)
- **E0. Port:** the integer event engine runs the CELL_EVO body (S1-S6, frozen converged numbers, no evolution). Pass: it solves A/B/A+B on the frozen holdout v1 within ±.05 of the float body, on BOTH machines.
- **E1. Adaptive Queen:** the machine probe plus a grown body sized to each machine. Pass: same genome on Aster and Mac; the bigger body is not worse; the units-per-second figure is recorded.
- **E2. Forever runtime:** continuous life, rolling saves, kill-and-resume. Pass: kill -9 then resume loses only the time since the last save; killing one tile doesn't kill the body.
- **E3. Machine senses:** a byte-stream world, food = energy, the first language contact.
- **E4. Queen evolution:** growth-rule evolution running in the background, forever.

**Split:** Aster builds E0 and E2 (x86/CUDA). The Mac builds its own E0 port and the machine probe for E1 (M5). Holdout v1 is the shared exam.

## 7. BRIAN'S DECISIONS (12-09 late). These override §3 where they differ.
1. **No fake food.** "food is fake, real is real." ELI2 lives on REAL machine resources ("the essence of what keeps eli alive and not a program"):
   - CPU cycles = metabolism (an OS-enforced CPU quota per sweep);
   - RAM = body mass (swapping = fever; being killed for lack of memory = death);
   - cache locality = comfort;
   - a predictable world = "love", because surprise costs real cycles;
   - people = real providers of more machine.

   For replay, the real budget granted each sweep is logged. Brian's caution: "a slippery slope". The guard: the laws are one fixed local kernel; nothing reads goals or outcomes.
2. **No Queen/body binary.** The genome is bytes INSIDE the body. Every tile carries and reads its genome locally (DNA in every cell). There is NO Queen process: the "Queen" is the genome being read by the body itself. Budding copies the genome bytes with real copy errors.
3. **Home:** RAM/CPU first. VRAM is a second organ or hemisphere with its own tiles and genome copies, joined by a slow tract over PCIe. E0 measures RAM vs VRAM (events/s per byte).
4. **CELL_EVO is stopped** (STOP_POINTS_20261209.md). Its evolution may continue on Brian's M4 iPad. Both Aster and the Mac put all effort into ELI2.

## 5. What only Brian can answer (both answered in §7)
1. **Food.** What is "food" for a machine organism? My conjecture: energy is granted when ELI2 predicts or answers its world correctly (world physics, accounted), and is spent on every event. Or is it something else in your view?
2. ~~Name~~ **RESOLVED by the Mac:** `~/ELI2/sched` on the Mac is the live shared job scheduler, so no folder gets renamed. The organism is called ELI2; its code lives in `AJ DOCS/ELI2_MACHINE/` (Aster) and the Mac's equivalent.

## 6. Amendments v0.1 (Mac critique, 12-09; all adopted)
- **Mixed cores.** The M5 has 24 GB unified memory and 15 cores: 5 with 16 MB L2 and 10 with 8 MB L2. The Queen probes EACH core cluster's count and L2 separately. Tile clocks run on a logical sweep counter, never wall time, so slow cores don't become a body asymmetry.
- **Placement.** The live body's event engine runs on the CPU (sparse events lose on MPS/GPU). The speed gain collapses from 34× to 3× past ~1M contacts because the work is cache-bound, so tiles must fit L2. The GPU is only for dense batch work such as evolution populations, never for the live body.
- **Bit-exact across machines.** Fixed update order, integer-only arithmetic, and a counter-based random number generator per tile. Aster (x86) and the Mac (ARM) must give identical results, so a difference between machines is never confused with a bug.
- **E0 pass rule tightened.** S≥256 fresh seeds (S=64 has SE ±.08). Float reference genome named NOW: R2_wide + plateau, no push. The v1 baselines are running on the Mac.
- **Energy counted in-program:** events and bytes, never measured power or time, so host load doesn't decide who starves and every life can be replayed.
- **Forever on macOS:** launchd, with sleep, App Nap and caffeinate handled; atomic saves (temp file, F_FULLFSYNC, rename); a RAM budget with headroom, because macOS kills processes under memory pressure. Aster: systemd user service with the same atomic saves.
- **ALIVE TEST for E2** (v0.2, the Mac's numbers adopted). All four must pass:
  - (a) **Bounded activity with no input:** between 1% and 20% of units firing for 10^6 ticks; never silent, never a seizure.
  - (b) **Scarcity:** with food halved, the body shrinks but survives (partial death allowed) and regrows when food returns.
  - (c) **Still learning when old:** a new contingency learned after 10^6+ ticks, no slower than a newborn with the same genome. A plasticity-off copy must fail it.
  - (d) **Damage:** kill 10% of tiles; within 10^5 ticks the old task is back within .1 of its pre-loss score.
- **SAFETY STOP before E3** (v0.2):
  - (e) **The OS enforces the sandbox, not ELI2's own code:** a dedicated user account (Aster) or sandbox-exec (Mac).
  - (f) **Limits and kill switches:** a disk quota and write-rate cap; the kill file is checked every sweep; an external watchdog kills it on a missing heartbeat.
  - (g) **Output is data only, and the saves stay out of its reach:** no AI or script ever executes or acts on ELI2's output without a human in the loop. Rolling saves live outside its writable area.
- The Mac path is ~/ELI2_MACHINE.
