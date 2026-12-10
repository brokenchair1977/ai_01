# FOOD1 result (Aster, 2026-12-10). Protocol: PROTOCOL_FOOD1.md, frozen before the search.

**Setup.** Each food got an equal search (20 generations × 16 bodies) for its own learning law.
- Verdict: fresh seeds 300M+, 1024 worlds, 6 conditions ("burst" and "base" never trained on).
- "learned" = learning on minus learning off. NEG is the hard test: respond to A and to B but NOT to A+B. POS is partly free from input structure.

| food | NEG | NEG learned | POS | POS learned | learned NEG+POS |
|---|---|---|---|---|---|
| SIGNAL (drive + body senses it) | .631 | +.623 | .894 | +.361 | **.984** |
| COMMIT (changes kept only when fed) | .652 | **+.644** | .748 | +.215 | **.859** |
| CYCLES+drive | .195 | +.190 | .763 | +.280 | .470 |
| COMMIT+drive | .155 | +.147 | .696 | +.163 | .310 |
| CYCLES | .113 | +.108 | .519 | +.054 | .162 |
| ENERGY (drive only) | .082 | +.074 | .513 | −.020 | .054 |
| QUIET | .066 | +.051 | .509 | −.022 | .029 |
| NONE | .004 | −.004 | .434 | −.099 | −.103 |
| QUIET+drive | .000 | −.015 | .476 | −.052 | −.067 |

Per condition, NEG/POS:
| food | gap45 | cue10 | decoy | burst | cue10_dec | base |
|---|---|---|---|---|---|---|
| SIGNAL | .70/.86 | .17/.89 | .69/.93 | .98/1.00 | .24/.71 | 1.00/.98 |
| COMMIT | .96/1.00 | .13/.75 | .75/.80 | .73/1.00 | .33/.50 | 1.00/.45 |

**Verdict by the frozen rule (highest learned NEG+POS):** SIGNAL first, COMMIT second.
- COMMIT is best on the hard test (NEG learned +.644 vs +.623) and on the 45-tick memory gap (.96/1.00 vs .70/.86).
- COMMIT is weaker on POS, faint cues and "base".
- Raw energy (ENERGY, CYCLES, QUIET) teaches almost nothing. NONE and QUIET+drive learn nothing.

**Reading.** Electricity/cycles alone is not what makes a body learn. What works:
(a) the body senses its own gain (SIGNAL = interoception), or
(b) the gain decides which changes are KEPT (COMMIT = persistence in RAM).
COMMIT needs no signal and no drive; it is the most machine-native. This agrees with STAY0a: without a teacher, plasticity after damage drifts away; the energy gain is what turns change into repair. STAY1 carries both as heritable genes (gi, gk) that can evolve to 0, so evolution decides.

Copies only. Live ELI, its state and the shared kernel were untouched.
