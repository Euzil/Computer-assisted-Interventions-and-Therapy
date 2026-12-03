# Demonstration selection

The default live hybrid + STOP / Execute-1 viewer offers reviewed demonstrations.
`--all-starts` restores all 120 starts per organ. Other navigation modes expose all
requested starts. This display filter does not change the test split, batch
evaluation, model, planner, STOP rule or existing benchmark denominator.

| Organ | Case | Reviewed start ordinals | Packaged replay |
| --- | --- | --- | --- |
| Gallbladder | 00037 | 007, 013, 019, 025 | 025: STOP at 29 steps |
| Pancreas | 00001 | 007, 013 | 007: STOP at 15 steps |
| Pancreas | 00007 | 007, 013 | — |

Selection requires a recorded STOP success, at least 10 executed steps, at least
20 mm net approach to the nearest reference pose, a final distance of at most
15 mm and angle of at most 20 degrees to that nearest pose, and a path-length /
start-to-end displacement ratio of at most 1.5. Initial single-frame STOP must be
false, the final target must be away from the image boundary, and contact,
observation and STOP replay checks must pass. Cases used to develop the pancreas
STOP rule or carrying a case-specific relation override are outside this default
showcase. These are presentation criteria, not new navigation success thresholds.
Goal poses remain evaluation/display data, never planner inputs.

The gallbladder replay also meets the full-SG criterion at its final frame.
The pancreas replay meets STOP; it does not meet the final full-SG criterion.
The viewer displays both criteria separately.

The 2026-11-30 review covered all 240 start configurations, all 32 goal views,
and all **240 complete closed-loop episodes** across both organs: 40 existing
recordings and 200 additional runs. All 11,182 observed frames were independently
resampled from CT, compared with saved graphs, checked for contact and used to
recompute STOP. Observation comparisons (1e-5 tolerance), contact checks, STOP
outcomes and world/body pose consistency all passed. One goal view retained the
previously noted 1.52e-5 feature difference with unchanged node/relation membership.

All 240 initial and final views were inspected in contact sheets; 48 comparison
sheets show the initial, middle, final and reference views of every episode.
The browser check loaded initial and final observations for every one of the 240
starts, with anatomy surfaces present and no JavaScript exceptions.
Fifteen pancreas starts already met the initial single-frame target condition;
this does not imply proximity to a reference pose. Such starts are omitted from
search demonstrations.

| Organ | STOP arrivals, all starts | Full-SG ever matched | Eligible demonstrations | Default demonstrations |
| --- | ---: | ---: | ---: | ---: |
| Gallbladder | 78/120 | 6/120 | 12 | 4 |
| Pancreas | 109/120 | 9/120 | 15 | 4 |

The display criteria were fixed before the additional 200 runs. The existing four
featured starts per organ remain the default; other qualifying starts are listed
as alternatives in the review metadata. The 53 unsuccessful episodes remain in
the complete review. The original 20-trial-per-organ benchmark summaries remain
15/20 for gallbladder and 17/20 for pancreas. The all-start counts above combine
the 40 original recordings and 200 new runs; they are separate from those subset
results. Curated demonstrations are not an estimate of aggregate performance.

Machine-readable selection: `configs/demo_catalog.json`. All 240 per-start and
per-episode review decisions and complete-test outcomes: `metadata/demo_review.json`.
