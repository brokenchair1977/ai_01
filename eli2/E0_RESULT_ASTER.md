# ELI2 E0, Aster x86 port: FUNCTION PASS (12-09)
Integer machine body (eli2_body.py, spec v0.2) vs the float reference (R2_wide + plateau, no push), holdout v1 conditions, 1024 fresh worlds each.
NEG/POS (learning off: POS):

| condition | float | integer | Δ |
|---|---|---|---|
| gap45 | .133/.533 (.625) | .098/.520 (.641) | −.035/−.013 |
| cue10 | .223/.730 (.67) | .213/.756 (.646) | −.010/+.026 |
| decoy | .682/.928 (.66) | .684/.916 (.641) | .002/−.012 |
| burst | .984/.955 (.596) | .977/.945 (.619) | −.007/−.010 |
| cue10_dec | .232/.691 (.586) | .236/.682 (.514) | .004/−.009 |
| base (battery) | 1.0/.977 | 1.0/.975 | 0/−.002 |

Every row is within ±.05 (pass rule). Learning off: NEG 0 everywhere in both bodies. The POS rows with learning off (.5-.65) are R2_wide's known innate bias and match between the two bodies.
Speed: 28-49 M events/s on 16 threads (parallel worlds), dense per-tick at E0. The event-driven / lazy form is E1.
Bit-exact hash (world 1, 10 trials, cue .3, N 25): 2f40f71c273b0aa7460efec52b6e686c3e6ae5e30e33a69e9cf3bf4d445c6bb5
genome.npz sha256 (G+TH+PH+LUT bytes): f1454d091c3d7601c353457423ed622bb82eae4111bd5894522216317d716bf9
