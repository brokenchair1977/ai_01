# ELI v1 body: design draft for audit (chat 14, 12-11)
Rules: Brian's 7 (no faked smarts; functional; dumb local parts on RAM/VRAM; save tokens; cross-domain; side runs; grow the Queen). Everything below is a local law or a Queen build step, with no program deciding behaviour.

## Parts
1. **Senses.** Word organ: a frozen lookup (MiniLM → 12 PCA axes as ON/OFF line pairs → top-8 of 25 lines). Machine senses come later. It only maps word → pattern; no generation.
2. **Sparse layer (KC-like).** Each tile has 600 cells with sparse fan-in (4-8) from the sense lines, local inhibition, and the top ~5% active per input. This makes each item touch its own cells.
3. **Outputs.** Many output groups, not 2: K = 16 to start, read by the most-driven group. Each output group has its own inhibition.
4. **Contacts (laws 1-5).** w is 16 bits. Read-only by default.
   - elg: a coincidence counter (pre AND output), cleared each episode.
   - A write needs elg ≥ θ AND a body event on that tile.
   - Write is bidirectional: depress the failed output, potentiate the alternative, with the S gene.
   - A lock bit is set on write; fast plasticity is frozen on locked contacts.
   - Reconsolidation: a new contingent event on a locked contact unlocks it, rewrites it and relocks it.
5. **Body events (third factor).** Physical only:
   - E1: state wiped (the world erase, as in tests).
   - E2: the tile's cycle budget was exceeded (it lost ticks).
   - E3: RAM eviction (state paged out).
   No score or reward is read.
6. **Growth (law 6).** When a tile's locked fraction passes the gene G_full, the Queen adds a fresh tile, wired from the genome by a counter rng. New writes favour the newest tile through a recency gain gene.
7. **Placement.** Active tiles go in VRAM (GPU kernel, one thread block per tile; the event flag is one shared word). Quiet, locked tiles go in RAM and wake on a cue match. Disk holds dated backups only (clones).
8. **Determinism.** Integer Q16 with a counter rng: bit-exact across CPU, GPU, Mac and resume.

## Open (being tested)
- sparse write (elg threshold vs KC layer) → then the padding retest (Mac);
- the sequence law (no chaining yet);
- E2/E3 as real events in the live body.

## First test (Mac, small)
16 tiles, K = 16 outputs, 1024 words (animal/artifact + 14 other WordNet classes), E1 only.
Measure:
- learn and unseen transfer;
- retention of old blocks over 10k episodes;
- revision;
- tiles grown;
- RAM per item.
Bit-exact off-switch checks first.

## Audit asks
Find anything that is a hidden program, faked smarts, or unbiological without a functional reason. Find missing laws, and cheaper hardware mappings.

## AUDIT v1 (iPad, 12-11) — ACCEPTED, these override the text above
1. Add a control: random sense codes at the same sparsity. Report ELI transfer minus that control.
2. NO "potentiate the alternative" when K>2 (it would be a hidden teacher). Depress the chosen output only, or potentiate all non-chosen outputs equally. Test both.
3. Top-5% and output readout must come from inhibition dynamics only: no host sort or argmax.
4. Waking is by the tile's own activity threshold, driven by the cue. No host index.
5. Reconsolidation: the result conflicts. It works under quiet conditions (Mac, .986), but under noise (iPad DCR9) p.05 D10000 gives +.11 vs +.49 for the permanent lock. Default: PERMANENT lock, with growth as the revision path (songbird crystallization). Recon stays a test arm.
6. E2/E3 are dropped as third factors (non-contingent, OS-timed). E1-type world-contingent events only; E2/E3 are logged.
7. Law 4b added: fast plasticity on unlocked contacts with H1000 decay plus the activity gate.
8. Growth is capped by a genome gene (max tiles), plus a later pruning law.
9. The GPU event word uses a fixed reduction order.
10. Locked weights are packed to 4-8 bits, with lock bits as a bitset.
