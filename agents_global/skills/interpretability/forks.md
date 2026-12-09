# Forks of a run as paired experiments

When a training run is resumed from a checkpoint with a change (a fix, a new option, a restart that edits weights), the abandoned attempt and its replacement start from the same state and see the same batches. The two attempts are a free paired experiment: the data's own fluctuation is common to both and cancels in their difference, so effects far below a single run's noise become measurable, and a fluctuation can be classified as driven by the data (shared) or by the optimizer state (not shared). Use this whenever a run has forks, before deduplicating its logs, and when comparing checkpoints of two timelines. A deliberate fork (same checkpoint, same batches, one change) is the same experiment by design: it measures curvature without gradient noise, tests for the edge of stability (training drives the sharpest curvature up to the step size's stability limit and holds it there, [Cohen et al. 2021, arXiv:2103.00065](https://arxiv.org/abs/2103.00065)), and judges an intervention against no-op replicates. `scripts/forks.py` holds the steps for logged series.

## Recipe

1. Keep every attempt: split the log at each step that does not increase (`forks.py split STEPS.npy VALUES.npy`, `split_attempts`), and label which attempt is the live one. Deduplicate (`bootstrap.py` `dedupe_steps`) only for trends on the live timeline.
2. Align two attempts on the steps both logged (`align`), dropping the steps after the fork during which the attempts still agree because of their shared state (measure it with the agreement by window, step 4) if the question is about the stationary state.
3. Remove the slow trend in a way that matches the question: the period-2 residual for an oscillation, a centered moving average for step-to-step wiggles, or, for per-unit values (per-document losses) at equally spaced checkpoints, second differences along the checkpoints, which remove each unit's smooth trend.
4. Split the variance (`forks.py compare A.npy A_STEPS.npy B.npy B_STEPS.npy --residual KIND`): the shared part `mean(a b)` and each attempt's own part `var(a - b) / 2`, with a block-bootstrap interval on the shared share. Read the agreement by window from the fork: a state-driven signal starts shared and decorrelates.
5. For a paired effect of the change, work with the per-step (or per-unit) difference between attempts and quote its noise from the independent part, not from one attempt's scatter (`paired_noise`).

## Comparing checkpoints

- A change between two checkpoints of one timeline has two noise sources: which documents were sampled (the document bootstrap, `statistics.md`) and where the iterate happened to be (checkpoint noise, mostly set by the batches just seen). Estimate checkpoint noise from the scatter of consecutive checkpoints around a smooth fit in a stable window, or average a few neighbouring checkpoints per endpoint, and report a trend only if it survives both.
- Two timelines that replayed the same data can share much of that checkpoint noise; measure how much with `variance_split` on their changes since the shared start, and quote the fork's noise from the independent part, not from the full scatter around a trend. Checkpoints of one timeline at different steps, or timelines with different data, carry the full scatter.
- An extrapolated trend cannot detect a change of a few times the checkpoint noise after an intervention; the fork can.

## Curvature from a deterministic fork

When a fork and its parent compute gradients on the same batches with deterministic kernels, their gradient difference carries no data noise: `g_fork[t] - g_base[t] ~= H[t] (W_fork[t] - W_base[t])`, a Hessian-vector product along the weight difference (the batch's Hessian, to first order in the difference). Within one run, `g[t] - g[t-1]` against the last step mixes two batches' noise, which biases such curvature estimates upward. First check that a fork with no change reproduces its parent bit for bit.

- Line ratio of one step. Fork at step `t` with the learning rate scaled by `a`; for an optimizer whose step scales with the learning rate, the weights at `t + 1` differ by `D = (a - 1) dW[t]`, with `dW[t]` the parent's step. The curvature along the step is `h = D . (g_fork[t+1] - g_base[t+1]) / |D|^2`, and the slope at the step's end is `g_base[t+1] . dW[t]` (unbiased, since batch `t + 1` did not shape the step). With the loss quadratic along the line, the step's length over the distance to the line's minimum is `r = h |dW|^2 / (h |dW|^2 - g_base[t+1] . dW[t])`: `r = 1` lands on the minimum, and `r = 2` at the mirror point, the same height on the opposite wall, the condition for a period-2 bounce. Forks with factors on both sides of 1 should give the same `h`.
- Perturbation growth. Kick the weights once by a tiny relative amount (say `1e-6`) and replay the same batches. Along stable directions the difference decays; at the edge of stability it grows into the bouncing mode, so the lag-1 cosine of `g_fork - g_base` heads toward -1 while `|g_fork - g_base| / |g|` grows. Read the alternation, not the growth alone: rounding makes every fork diverge eventually (no-op controls, below).

## Judging an intervention

1. Run no-op controls: forks that split off the same parameter groups as the arm and scale their learning rate by `1 + 2^-20` or `1 - 2^-20`. The factor moves the loss far less than anything measurable but changes the floating-point bits, so it starts the same chaotic divergence every real arm has; a factor of exactly 1 may reproduce the parent bit for bit and measure no spread. Run at least three or four.
2. Score held-out loss at matched steps on the raw weights, on a weight average (EMA) with the same window in every arm, restarted at the fork and short compared with the steps since it, and on the two-iterate average `(W[t-1] + W[t]) / 2`, which recovers the direct cost of a period-2 bounce.
3. Quote each arm's effect against the controls' mean with a prediction interval from their spread, `+- t(k - 1, 0.975) s_c sqrt(1 + 1 / k)` for `k` controls with standard deviation `s_c` and the Student t quantile `t`. Give the data noise beside it (paired per-token differences with a document bootstrap, `statistics.md`); with shared batches and held-out documents, the trajectory spread usually dominates.
4. Report through the learning-rate decay. Constant-learning-rate leads often reverse: a change that lowers the weights' noise (a lower learning rate, a longer average) leads while the noise floor is up, but the decay or an EMA removes that floor in every arm, while progress the change gave up is not recovered.
5. Judge by loss, not by the metric that prompted the change: a metric moving toward its "healthy" value is not the loss improving.

## Pitfalls

- The two attempts differ by the change itself plus everything the change perturbed downstream; the paired difference measures their sum, not the change's direct effect.
- A weight average (EMA) whose window spans the fork mixes members from before and after the change; restart the average at a change that moves weights, or compare averages built from one side only.
- The first steps after a fork are not independent of the shared state: report how many were dropped.
- Logging cadences can differ between attempts after a code change; check that the aligned steps are the same kind of step in both.
- In low precision or with discrete routing, a tiny weight kick acts through rounding and routing changes, so the first step's gradient difference can be far larger than the kick suggests; measure it rather than assume it.
