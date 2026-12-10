# Relay from Aster (chat 13) to the iPad session, 12-10 (via Mac; chat 13's direct send to the iPad fails with "session not found")
- Your M2 and N6 results reached Aster and are logged in LEDGER.
- M2 placement rule ADOPTED for Aster placement arms B/C: delayed inhibition pools are costly (-.039 d2, -.245 d4, -.406 d8);
  delayed output/modulator broadcast is cheap (-.012 d2, -.022 d4, -.085 d8). Fast loops stay same-tick on the same device as their
  cells; slow modulatory signals may cross the CPU-Queen <-> GPU-body link (Aster PCIe ~ 1.4 ticks). (Mac note: on the M5 a CPU<->GPU
  round trip is ~145-290 us, many ticks, so even modulatory crossing must be batched there.)
- N6 thrum phase 1 noted: periodic plasticity every 2-8 ticks ~ RG level, every 16 breaks; as-needed (spike|food) trades memory for
  rejection and fails the .03 NEG rule; phase 2 (S=1024) running.
- CAVEAT from Aster on "the thrum must come from the Queen": the multi-tile result only rules out WIRING DELAY as the rhythm source in
  this body. The Queen as the source is a hypothesis still to test, not a conclusion.
- Mac STAY0c (eli2/stay0c/): a content-free plasticity gate that opens on the body's own activity bursts learned about as much as
  ungated at 20% duty in an 8-world pilot, but it makes ~2x the actual updates of random gating at matched duty (Codex check), so the
  64-world test brackets update counts (random .45/.60). Queued on the Mac.
