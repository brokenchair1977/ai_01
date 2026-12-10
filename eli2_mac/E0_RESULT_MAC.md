# ELI2 E0, Mac (M5 Pro, ARM): PASS (12-09)
- Aster's eli2_body.py on the M5: hash 2f40f71c273b0aa7460efec52b6e686c3e6ae5e30e33a69e9cf3bf4d445c6bb5 = Aster's. x86 = ARM.
- Mac INDEPENDENT port (eli2_body_mac.py, written from spec v0.2): same hash, after adopting four readings the spec left open (now spec clarifications):
  1. birth = tick 0, each trial starts with tick += 1 (first lived tick = 1)  2. claws/contacts/learning over all KMAX=600, only k<K fire
  3. input rates summed in integer Q32 (bg + cue + .3 decoy 1288490189 + .23 burst 987842478)  4. battery base trial T = 50.
- Same seeds (93M), S=1024, 90 trials, last 30: every holdout row EQUAL to Aster's integer table (gap45 .098/.520, cue10 .213/.756,
  decoy .684/.916, burst .977/.945, cue10_dec .236/.682, base 1.0/.975). Learning off NEG 0 on holdout rows.
- Speed (dense E0, numba): 1 world 147k ticks/s, 3.7M events/s, 2.4 ns/byte; 15 worlds on 15 cores 936k ticks/s, 23.8M events/s, .37 ns/byte.
- Note: genome_build.py decodes in float32 (comment says float64) and rounds half-even; a float64 build differs by 1 LSB in TH[14] and 2212 LUT
  entries. Harmless because genome.npz is the authority, but fix the comment or decode in float64 for v1.
