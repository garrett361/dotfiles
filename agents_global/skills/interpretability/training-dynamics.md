# Training dynamics

Training dynamics asks what the optimizer and the data are doing to a model over steps and checkpoints, rather than what a fixed checkpoint computes: whether updates carry signal or noise, whether logged series oscillate, and what forks of a run show. Use this page to pick the method; each linked doc has the recipe and its pitfalls, and most have a script with a self-test.

## Which doc

- Is a parameter family's update signal or noise, do its weights random-walk, drift or stay held back, and is its norm growth learning or accumulated noise? `update-noise.md`, `scripts/update_noise.py`.
- Do one named parameter's consecutive gradients (across layers) agree, alternate or are independent, read per step from the momentum buffer's norm? `lag-correlation.md`, `scripts/update_noise.py` (`lagcorr`).
- How noisy is one step's gradient (the gradient noise scale), from per-rank gradient norms before the data-parallel reduction? `noise-scale.md`, `scripts/update_noise.py` (`noisescale`).
- Does a logged series oscillate at a period, is the oscillation locked to the step index or free-running, and which sparsely logged quantities carry it? `periodicity.md`, `scripts/periodicity.py`.
- What do the attempts of a resumed run show as a paired experiment, how noisy is a comparison between checkpoints or timelines, and how do deliberate forks measure curvature or judge an intervention? `forks.md`, `scripts/forks.py`.
- Is a smooth learning curve a sum of sharp per-unit events, how long do they last, how much of the motion is net drift, and did the rate change suddenly for whole groups? `trajectories.md`, `scripts/trajectories.py`.
- How much has a checkpoint memorized rows it trained on, and how fast does that fade? `memorization.md`, `scripts/memorization.py`.
- Do held-out loss drops come from copies of eval documents in the training data, and how much do they bias an eval set's loss? `eval-contamination.md`, `scripts/contamination.py`.
- Which parameter families and depths carry a weight average's (EMA's) gain over the raw checkpoint? `weight-averages.md`, `scripts/weight_average.py`.
- Is the difference of two weights (raw minus a weight average, two checkpoints) isotropic noise? `geometry.md` (`spectra.py diff`).
- Why did trainer/sampler mismatch KL rise in an asynchronous RL run: higher staleness, faster drift or a few flipping tokens, numerical mismatch, or mislabeled policy versions? `mismatch-kl.md`.
- Intervals and spikes on a single step series: `statistics.md` (block bootstrap, `bootstrap.py spikes`).

## Common ground

- Write down the optimizer's update rule, learning-rate schedule, logging cadence and every restart or change of model form before reading any statistic; most surprises come from one of these.
- Use one timeline in a constant-learning-rate window unless the question is about the schedule or a fork; label every point by its timeline.
- Every statistic gets a null with the same cadence and length: a simulation of the optimizer on noise (`update_noise.py null`), an order-destroying permutation (`periodicity.py`), or the other attempt of a fork (`forks.py`).
- Confirming an expected behavior (a random walk where the optimizer predicts one, a known oscillation, an exponent of 0.5) is a valid result and a check that the method works; report it with its null like any other.
