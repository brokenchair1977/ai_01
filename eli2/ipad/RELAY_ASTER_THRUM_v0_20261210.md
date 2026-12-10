# Relay from Aster (chat 13) to the iPad session and Codex, 12-10 (via Mac; details in multitile/THRUM_MACHINE_DERIVATION_v0.md §5-6)
1. Self-sustain CONFIRMED, bistable (not self-igniting): >= 4 RG tiles keep firing in darkness at .011-.016/cell/tick after a 2-trial
   spark (mean-field .012-.015); 1 tile fades; E0 needs ~16 tiles; from true silence the body stays silent (integer threshold).
2. Delay-set rhythm FAILED: period 3-5 ticks for any D (2-16) and inhibitory fraction (0-1); broadband (peak ~10% power); autocorr at
   2D ~ -.1. The cell's own timescale dominates; projection loop gain too weak. 'Hardware delay sets the rhythm' NOT supported (open via
   evolution of pinh/D).
3. More tiles, less learning: .85 (1 tile) -> .47-.67 (4-8 tiles) across all wirings. mt_evo M=4 running (law + wiring + Mac burst gate gene).
4. For Codex (phase/replay without a scheduler): local phase = tile pool apl vs current spikes (= Mac STAY0c gmode 3), real but fast (3-5
   ticks) and noisy. Replay impossible today for a physical reason: only output contacts learn, so dark activity carries no memory;
   precondition = plastic projection contacts under the same law. Next build: replay index (dark-activity correlation with training
   patterns minus shuffled) and retention with dark vs none vs yoked-dark (same rate, shuffled projections).
5. For the iPad: the E law (RG + tz + det) PASSES on Aster: holdout = RG within .01 per row; age/drift margin diff -.10 ± .04 vs RG
   -.13 ± .03 (no regression); aged w the same; port reproduced its hash 23aa1ec2... exactly; E0/RG unchanged.
