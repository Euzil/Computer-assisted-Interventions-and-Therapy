# Navigation protocol

The default is the original packaged model with hybrid branch selection and frozen
observed STOP arrival. Each replan uses History-10 from actual accepted CT states.
Eight actions are imagined in ten-frame chunks, up to 300 frames. A branch stops
imagining at its first full-SG match or first invalid prediction. Only the first
selected action is executed by default, then a fresh CT observation is obtained.

## Selection

A full-SG match requires the target organ to be visible and distance ≤ threshold.
Distance is the equal mean of presence disagreement, standardized node attribute
error, standardized pair geometry error, and relation disagreement. Relations use
the model's unordered-pair multihot representation. Frozen thresholds are
0.05734916282393244 (gallbladder) and 0.06316087892731241 (pancreas), fitted on
training data. Their original calibration records are in `configs/goal_matching/`.

If any valid branch reaches a goal, choose minimum cumulative translation from the
current pose through its first match. Ties use match frame then branch index. Rotation
is checked for validity but is not added to millimeter path length.

Otherwise, choose minimum SG distance over all valid predicted frames and goals;
ties use travel to that frame, frame number, then branch index. Fallback does not
require a match or guarantee monotonic distance improvement. With no valid candidate,
execution ends without a success.

The recorded 40-episode hybrid subset contains 1,855 replans: 11 shortest matching
paths, 1,843 closest-SG fallbacks, and one no-executable-candidate result. On fallback
selections, the median closest predicted frame is 29 for gallbladder and 10 for
pancreas. These counts refer to the integrated STOP-arrival run.

## Arrival

Both full-SG and STOP criteria score actually observed SGs. The default episode
ends only on STOP; the first full-SG hit is recorded as a secondary metric.

STOP requires the target's area, centroid x/y, bbox width/height to be individually
within the frozen scaled tolerances. Its adjacent-to and left-of relation sets,
projected to jointly visible structures, must be nonempty and identical to the
goal. Features and relations must pass for the same goal within a frame. Three
consecutive accepted post-execution frames must pass; goals may differ across
those frames. The initial observation does not advance the streak.

Gallbladder full-SG matching uses five goals; STOP uses its primary family of
three. Pancreas uses three for both. Case 00093 gallbladder ignores liver relations.
The pancreas STOP rule originated in development on test case 00037; that case is
not an independent validation of the rule. Parameters and original implementation
hashes remain frozen in `configs/stop/frozen_stop_rules.json`.

## CT execution and metrics

The reconstructed `ct_outer_skin_quadratic_v1` environment projects onto the
label-derived outer skin, aligns the probe to the normal, and checks movement and
contact. Proposed and executed actions are limited to 4 mm / 10 degrees.
It is a versioned reconstruction of the surface executor, not the missing original
upstream surface implementation.

Goal-view translation and rotation displayed in the viewer are evaluation metrics.
The 10 mm plot guide does not define STOP. Successful STOP arrival need not imply
full-SG matching or a particular goal-pose distance. Interrupted live episodes are
excluded from the viewer's completed-trial count.
