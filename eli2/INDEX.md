# ELI2 docs index (iPad session, 12-10)

## Read first
| File | What it is |
|---|---|
| `ELI2_BLUEPRINT_v0_20261209.md` | The design and Brian's decisions: machine-native organism, Queen = machine-adaptive builder, no fake food (§7). |
| `eli2_kernel_spec.md` | Bit-exact integer kernel. v0.1 body; **§5 v0.2 overrides**; §6 v0.3 readings. |
| `ipad/SPEC_GAPS.md` | What v0.3 still leaves out (the world, Q16 restatements, hash layout) + the round-to-nearest dead-band finding. Candidate §7 for v0.4. |

## Code
| File | Role | Check |
|---|---|---|
| `genome.npz` | The integer law (G[23], TH[16], PH[4], LUT[16384]). The authority. | sha256 f1454d09… |
| `genome_build.py`, `float_ref.py`, `ref_genome.npy` | Float genome → genome.npz (Aster only; needs CELL_EVO from the resume pack). | |
| `eli2_body.py` | E0 integer body, numba (Aster x86; also run on Mac ARM). | `python eli2_body.py hash` → 2f40f71c…c6bb5 |
| `eli2_body_e0_frozen.py` | E0 body as it was before the E2 refactor. | same hash |
| `ipad/eli2_body_np.py` | Third port, pure numpy, vectorized (iPad session). | `python ipad/eli2_body_np.py hash` → MATCH |
| `eli2_live.py` | E2 forever runtime (save, resume, KILL file, reshuffles). | `python eli2_live.py /tmp/x 2000` → 223ea472…0bb2a |
| `ipad/test_eli2.py` | Regression harness: primitives, birth, E0 hash (numpy + numba), cross-port, E2 hash. | see below |

## Results
| File | What |
|---|---|
| `E0_RESULT_ASTER.md` | E0 function pass on Aster (integer vs float, 1024 worlds). |
| `E2_RESULT_ASTER.md` | E2: kill -9 test, lifelong relearning over 100 reshuffles, first continuous life. |
| Mac E0 (in chat, not in repo) | x86 = ARM bit-exact; independent Mac port same hash; M5 speeds. |

## Old evolution (CELL_EVO), stopped 12-09
| File | What |
|---|---|
| `STOP_POINTS_20261209.md` | Every stopped run, its generation, saved genome, resume command. Priority: T2E_plateau → T3_gate → ARM_A → CTRL_bigS. |
| `CELL_EVO_resume_pack_20261209.tgz` | Code + saved genomes to resume them. |

## Fingerprints (all verified on the cloud x86 box, 12-10)
| Check | Hash | Aster | Mac M5 | iPad/cloud |
|---|---|---|---|---|
| E0 body, world 1, 10 trials | 2f40f71c…c6bb5 | ✓ | ✓ (2 ports) | ✓ numba + ✓ numpy |
| E2 life, 2000 blocks | 223ea472…0bb2a | ✓ | – | ✓ |

## Running the harness
```
cd eli2
pip install numpy numba pytest
python -m pytest -q -c ipad/pytest.ini ipad/test_eli2.py            # fast: 17 tests, ~3 s
python -m pytest -q -c ipad/pytest.ini ipad/test_eli2.py -m slow    # slow: 13 tests, ~2 min (E2 + 6 conds × 8 worlds × 90 trials × plast on/off)
```
