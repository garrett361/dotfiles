# Events and turns in training trajectories

A smooth aggregate learning curve can hide sharp changes in individual units (a document's loss dropping in one checkpoint interval) and changes of direction in what the model is learning. Use this when you have one value per unit per checkpoint (per-document losses at every checkpoint, per-probe scores) and want to know whether the smooth curve is a sum of sharp events, how long such events last, how much of the model's motion between checkpoints is net progress rather than churn that is walked back, and whether training turned at some point. `scripts/trajectories.py` holds the steps.

## Recipe

1. Build a `(units, checkpoints)` array on a fixed unit set, with checkpoint steps and unit weights (token counts), from one timeline.
2. Remove each unit's smooth trend and the shared common mode (`smooth_residual`): a polynomial in log step per unit plus the weighted mean residual as one more regressor, so a shift every unit shares is not counted as many events.
3. Flag single-interval jumps beyond `k` robust standard deviations of each unit's first differences (`jumps`), and report the drop rate minus the rise rate with a unit-bootstrap interval (`asymmetry`). Noise symmetric in time gives equal rates, so the asymmetry needs no noise model; it is the most trusted statistic here.
4. Measure persistence out of sample (`persistence`): after each selected event, the unit's later values minus a line extrapolated from the checkpoints before it, minus the same profile of quiet control units at the same interval, normalized by the event's depth. Near 0 means noise that reverts; near 1 means a lasting step.
5. Compare jump counts with two nulls, white noise at each unit's scale and an AR(1) surrogate fitted to each unit's residuals (`ar1_surrogate`), and report both. The AR(1) null is conservative when events exist, since events raise the autocorrelation it is fitted to; the white null is too liberal when residuals are autocorrelated.
6. For the trajectory as a whole, treat each checkpoint as the vector of `sqrt(weight)`-scaled unit values (`function_space`) and split the speed per interval into the share along the overall direction and the share along each unit's own smooth fit (`speed_split`): the drift share of the squared motion.
7. Test for turns with `turn_scores`: `1 - cos` between the displacement over the `w` intervals before a checkpoint and over the `w` after, against a permutation of those `2w` displacements. Show a positive control on the same plot (a known schedule change or restart).
8. If a mechanism is proposed for events (for example exposure to a near-duplicate in the training data), test it directly on a sample of events against control intervals.

## Pitfalls

- With `w` intervals on each side, permutations that keep the before/after split tie with the observed score, so the smallest attainable p-value is `2 / C(2w, w)`: at `w = 3` that is 0.1, and a 99% threshold can never be crossed. Use `w >= 5` for a 1% threshold (`turn_scores` raises otherwise).
- Principal components of any smooth curve or random walk look like polynomials or cosines, and a pure random walk puts about 61% of its variance in the first component (Antognini and Sohl-Dickstein 2018, "PCA of high dimensional random walks with comparison to neural network training"; Shinn 2023, "Phantom oscillations in principal component analysis", PNAS). Do not read loops or arcs in a trajectory projection as stages; use the speed split and the turn test.
- The per-unit trend fit absorbs part of every step, and a common mode pooled over units absorbs an event in a unit that holds a large share of the weight (use a leave-one-out common mode then). Measure detection power by injecting steps into the real curves, not into surrogates.
- With few checkpoints the robust standard deviation per unit is noisy, so jump rates exceed the Gaussian tail rate even for pure noise; compare against the surrogates, not against `P(z > k)` alone.
- Test whether event times cluster (shared dates within a group of units) against a permutation of event times within groups of similar units, not against a uniform rate.
- Per-unit checkpoint noise is mostly set by the batches just seen, so an event can be real and still be a property of the data order rather than of the model; a fork on the same data separates the two (`forks.md`).
