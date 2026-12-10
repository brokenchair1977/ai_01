# EQ1 calibration notes (Aster, 12-10, learning off, 6 worlds × 200 trials, context separation in the perturbation window)
- Reference wipe of h, v, xbar at t=25: decodable .47 (chance), so the context is stored in those transient states.
- Erase by input burst, same spike count as the spread version:
  - all 25 lines for 2/4/6/8 ticks: decodable .99 every time;
  - the 16 context lines for 2/3 ticks: .96/.95.
- None erased. The plateau is robust to input bursts.
- Decision before the freeze: the consequence is a direct, equal-work state write (600 writes either way). This is world physics on the body; nothing is scored.
