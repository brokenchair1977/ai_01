# N9: floor on the plateau h (iPad session, 12-11)
**Host: cloud x86 container, NOT the iPad; shared the CPU with DCR rung 2 (timings noisy).** Grid committed before run (9214d65).
Base = E law + sub trace floor 1024 (hash 3c32c307). S=1024 fresh seeds 117M. E3 check 8 worlds × 90 trials per row.

| row | score | gap45 | cue10 | decoy | cue10_dec | awake (incl. h) | E3 mism | dense s | event s | hash |
|---|---|---|---|---|---|---|---|---|---|---|
| base | .7107 | .36/.81 | .20/.74 | .65/.92 | .23/.70 | .337 | 0 | 3.95 | 15.06 | 3c32c307 |
| Fh 64 | .7080 | .34/.80 | .20/.76 | .65/.93 | .22/.69 | .337 | 0 | 4.18 | 6.96 | 2c07541c |
| Fh 128 | .7073 | .35/.78 | .20/.75 | .64/.93 | .23/.71 | .337 | 0 | 3.86 | 6.56 | 86053c86 |
| Fh 256 | .7046 | .33/.78 | .20/.75 | .65/.93 | .22/.69 | .337 | 0 | 3.97 | 6.65 | 07976c37 |
| Fh 1024 | .7070 | .28/.75 | .20/.78 | .68/.93 | .24/.71 | .339 | 0 | 3.97 | 6.71 | 3d5d2c65 |
| E (no floors) | .7072 | .43/.84 | .21/.72 | .65/.90 | .21/.66 | .655 | 0 | 3.76 | 10.46 | 23aa1ec2 |
Base learning-OFF .2682.

## Verdict
- KEEPS: Fh 64, 128 pass; Fh 256 at the edge (gap45 POS −.030); **Fh 1024 FAILS** (gap45 NEG −.086). Matches the predicted horizon.
- **The mechanism prediction FAILED: the awake fraction did not move (.337 for every Fh).** h is not what keeps contacts awake; my
  N7/E3 attribution was wrong. Event form stays exact (0 mismatches, new hashes per row) and stays slower than dense. **PAYS: none.**
- Status: **PAUSED: dense ships; event form not faster yet** (not shelved: Brian decides on shelving). The floors stay available genes, off by default.
