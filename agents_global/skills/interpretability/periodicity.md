# Periodicity in logged training series

A training metric can oscillate with a fixed period, most often 2 (up on one step, down on the next), from the optimizer bouncing across a sharp direction, from data interleaving, or from the logging itself. Use this to decide whether a per-step series (a gradient norm, a logit statistic, the loss) really oscillates at a given period, whether the oscillation is a free-running dynamic or an artifact locked to the step index, and which sparsely logged quantities carry it. `scripts/periodicity.py` holds the statistics and nulls.

## Recipe

1. Check every metric's cadence first (`cadence(steps)`): a metric logged every `k` steps cannot show a period that divides `k`, and a period-2 signal sampled on even steps only shows up as a slowly wandering offset whose sign follows the oscillation's phase. Keep one value per step (`bootstrap.py` `dedupe_steps`) on one timeline.
2. Remove the slow trend: the period-2 residual `x[t] - (x[t-1] + x[t+1]) / 2` (`alternation_residual`), or a centered moving average several periods long for longer periods (`detrend`).
3. Report two statistics, each against its null (`periodicity.py scan SERIES.npy --steps STEPS.npy [--period P]`): for period 2 the lag-1 autocorrelation of first differences (-0.5 when the values are white noise around a smooth trend, near 0 for a random walk, -1 for pure alternation), and for any period the periodogram power at `1 / P` over the median power at neighbouring frequencies.
4. Null: permute values within non-overlapping blocks a few periods long (`within_block_null`, 200 draws), which keeps the slow trend and destroys step order. Do not use a moving-block bootstrap here: each block keeps the oscillation inside it.
5. Only once a statistic falls outside its null, check the phase against the step index: per window of many periods, the mean of `(-1)^step` times the residual (`parity_amplitudes`, `phase_summary`). A phase locked to parity (every window the same sign) points to a deterministic loop, data or logging artifact; a phase that flips between windows points to a free-running dynamic such as an optimizer at its stability edge.
6. Data or state: if the run was resumed with a change, compare the oscillation between the two attempts over the same steps (`forks.md`). An oscillation driven by the data stays correlated between attempts; one driven by the optimizer state decorrelates over time after the fork (`agreement_by_window`).
7. Localize with sparse metrics (`periodicity.py carrier`): estimate the oscillation's local phase from one every-step series (`local_phase`), correlate each sparsely logged quantity's detrended values with that phase at its logged steps, against two controls: phase offsets far beyond the phase's coherence time (the null) and a bystander quantity expected not to carry the oscillation. Reading the phase one step later flips every correlation's sign automatically, so it is no check.
8. Size the oscillation's effect on what matters with a paired comparison where possible (the loss difference between fork attempts cancels the data's own fluctuation, `forks.md`), not with a single-series correlation, which shared data inflates.

## Pitfalls

- A period `P` shorter than twice the logging stride `k` is aliased: sampled every `k` steps it shows up at a different, longer period (a period-2 signal sampled on even steps becomes a slow offset). Read periods only from series logged at least twice per period.
- When scanning many frequencies or many series for any peak, correct for the number of looks (Bonferroni or a permutation maximum); a peak with only a few cycles in the window is weak evidence even when large, and slow cycles shared with a fork on the same data are mostly data.
- Checkpoints saved on an even stride all sit on the same phase of a period-2 oscillation, so weight comparisons between them cannot see it and can be biased by it.
- Anticorrelated consecutive gradients, as in a period-2 alternation, lower the optimizer's momentum norm ratio below its noise value and raise the momentum-gradient cosine above it (`update-noise.md`).
- Detrending with a window shorter than a few periods removes part of the oscillation; with a window much longer than the trend's curvature it leaves trend in the residual. Report the window.
