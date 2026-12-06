# Forks of a resumed run as paired experiments

When a training run is resumed from a checkpoint with a change (a fix, a new option, a restart that edits weights), the abandoned attempt and its replacement start from the same state and see the same batches. The two attempts are a free paired experiment: the data's own fluctuation is common to both and cancels in their difference, so effects far below a single run's noise become measurable, and a fluctuation can be classified as driven by the data (shared) or by the optimizer state (not shared). Use this whenever a run has forks, before deduplicating its logs, and when comparing checkpoints of two timelines. `scripts/forks.py` holds the steps.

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

## Pitfalls

- The two attempts differ by the change itself plus everything the change perturbed downstream; the paired difference measures their sum, not the change's direct effect.
- A weight average (EMA) whose window spans the fork mixes members from before and after the change; restart the average at a change that moves weights, or compare averages built from one side only.
- The first steps after a fork are not independent of the shared state: report how many were dropped.
- Logging cadences can differ between attempts after a code change; check that the aligned steps are the same kind of step in both.
