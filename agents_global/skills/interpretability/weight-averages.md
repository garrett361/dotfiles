# Attributing a weight average's gain to parameter families

A weight average of recent checkpoints (an exponential moving average, EMA, or a plain mean) often has lower loss than the raw checkpoint at the same step. Use this to find which parameter families (routed experts, attention, norms, embeddings) and which depths carry that gain, which points to where a per-family optimizer change (learning rate, momentum, averaging) could capture it in the raw model. The method builds hybrid models that take some parameters from the average and the rest from the raw checkpoint, scores them on the same tokens, and attributes the gain with paired intervals (`scripts/weight_average.py`).

## Recipe

1. Pick a raw checkpoint and an average whose members all come from one timeline and one model form. Build hybrids by overwriting parameters in the full state dict and setting it back, with a round-trip check (`workflows.md`, swapping parameters).
2. Score these arms as per-token losses on the same tokens, with document ids and the training loss mask: `base` (raw), `full` (the average), `fwd:FAMILY` (raw with one family from the average) and `rev:FAMILY` (the average with one family back from the raw checkpoint), for every family, plus depth bands of the largest family.
3. Run `weight_average.py arms.npz`: every arm's change from raw with shared Poisson document weights, each family's forward share `fwd / full` and reverse share (the loss the average loses without the family, over its gain), and the additivity gap (sum of forward effects minus the full effect).
4. Read forward and reverse shares together. When they agree and the additivity gap is near zero, family gains add up and the share is the family's part. When they disagree, families interact: a family can hurt when moved alone (it was adapted to the others' raw values) yet carry a large share by the reverse swap. The two bracket a family's part only when interactions are pairwise; with interactions among three or more families both can miss the exact split, which takes all `2^k` hybrids of `k` families and Shapley values over them (`routes.md`, `routes.py` `subset_values`, `shapley`).
5. Controls of matched size: move the family by a random direction with the same norm per matrix as the real move (`rand:FAMILY`), or back to an older raw checkpoint of the same timeline. A real move that costs far less loss than a random one of equal size lies in directions the loss barely sees. That does not separate learning from noise: optimizer noise is shaped by the curvature (anisotropic), so an isotropic random move is not its null, and when the noise is stationary a revert to an older checkpoint of the same distribution costs about nothing whether or not anything was learned. Use the interpolation fit and `update-noise.md` for that question.
6. Interpolate one family toward the average and past it (`lerp:T:FAMILY` for `T` in 0.5, 1, 1.5, 2) and fit `lerp_fit`: a parabola with its minimum near `T = 1` is what a pure-noise difference gives; a minimum beyond 1 suggests stronger averaging of that family would help further.
7. Depth axis: run the raw model's layers below depth `d` and the average's from `d` on, for several `d`, and plot the share of the gain recovered against `d`. A ramp means the gain is spread over depth; a step locates it.
8. Optionally compare the average's weights with the average of its members' outputs on the same tokens: similar gains mean the weight average's benefit is mostly the gain of averaging out checkpoint-to-checkpoint churn in the predictions.
9. Repeat at a second checkpoint (or a second probe set) before naming a family; the gain and its split can change with the average's window and over training.

## Pitfalls

- A forward share alone can be negative or above 1 when families interact; always report the reverse share and the additivity gap beside it.
- An average whose window spans a restart that edits weights, or a change of model form, mixes incompatible members; a family swapped from it can hurt for that reason alone.
- Shares scale with family size; give each family's parameter count, and use the matched-size random control before reading a large share as special.
- The gain is measured on one token set; check it is spread over documents (`statistics.md` concentration) and on a held-out set before generalizing.
- `T > 1` in the interpolation extrapolates along one difference vector; it is a proxy for stronger averaging, not the same as a longer window.
- Noise in the raw weights that is isotropic (`geometry.md`, `spectra.py diff`) and a family in a random-walk regime (`update-noise.md`) are the weight-side evidence that a family's share is averaged-out noise.
