# Recorded hybrid subset

Original weights, frozen STOP arrival, Execute-1, maximum 120 steps. Test cases
00001, 00007, 00037, 00093; starts 1, 7, 13, 19, 25. Each summary contains all
20 per-episode outcomes, including failures. Protocol files retain the hashes
of the implementation that produced these results on 2026-11-24. They are
historical run provenance, not a claim that the refactored source has those hashes.

Gallbladder: 15/20 STOP success, 34 median successful steps, 2/20 ever full-SG matched.
Pancreas: 17/20 STOP success, 17 median successful steps, 1/20 ever full-SG matched.
These are subsets of the 4 × 30-start benchmark. See `docs/NAVIGATION.md` for
criteria, STOP provenance and reconstructed surface-execution semantics.
