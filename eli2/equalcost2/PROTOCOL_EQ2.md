# EQ2: EQ1 with two design faults fixed (frozen 12-10 after the EQ1 result was seen; reasons stated)
Setup sha256 9b65dd4e24fe832d12e3e0f604308589594645421710a7083d155e08091e3f94. Smoke 5a309b7f7d6efdba15ccf2bd3663a355bd9ae9f18d2363bed6d96dffdacd81c8. seed 72_000_011 (fresh).
Everything is as in PROTOCOL_EQ1.md except:
1. **The yoked control was degenerate in EQ1.** The yoke had the same body and the same inputs, so being fed the master's consequence stream made it IDENTICAL to the master by construction (difference exactly 0). EQ2's yoke is a different body (world s+1000, same label parity) fed the master's consequence stream, so its consequences are uncorrelated with its own actions.
2. **The EQ1 readout was mostly coin flips.** With no food the output cells rarely fire, so 60-90% of decisions were ties. EQ2 action = the output receiving more summed drive in t 0..24: the same symmetric comparison, read before the spike threshold. Ties and spike counts are still logged.
Kill conditions and analysis are unchanged (eq_analyse.py). Run ID: EQ2_ASTER_20261209_2359
