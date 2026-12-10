# ELI2: machine-native organism (Aster1 files, 12-09/10)
- ELI2_BLUEPRINT_v0_20261209.md: the design and Brian's decisions (§7).
- eli2_kernel_spec.md: the bit-exact integer kernel spec (v0.3).
- eli2_body.py: the integer body (numba). `python eli2_body.py hash` → 2f40f71c…c6bb5. `python eli2_body.py 256` → holdout scores.
- eli2_live.py: the forever runtime. `python eli2_live.py /tmp/x 2000` → state 223ea472f8e7452fe1c9d355e133485552afebe2ceaec883cc8ad35acee0bb2a.
- genome_build.py / float_ref.py / genome.npz / ref_genome.npy: the genome. float_ref and genome_build need the CELL_EVO code from the resume pack in ../CELL_EVO.
- E0_RESULT_ASTER.md, E2_RESULT_ASTER.md: results. STOP_POINTS_20261209.md + CELL_EVO_resume_pack_20261209.tgz: the stopped CELL_EVO evolutions.
