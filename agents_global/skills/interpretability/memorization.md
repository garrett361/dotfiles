# Memorization of training data across checkpoints

A model's loss on the exact rows it just trained on is lower than on fresh rows of the same mix, and that advantage fades as training moves on. Use this to measure how much a checkpoint has memorized rows it saw, how fast that builds up and decays with the number of steps since the rows were trained, and to explain sharp loss drops of held-out documents by exposure to near-duplicates in the training data. `scripts/memorization.py` holds the statistics. Background: forgetting of memorized examples over training ([Jagielski et al. 2022, arXiv:2207.00099](https://arxiv.org/abs/2207.00099)), memorization dynamics of language models ([Tirumala et al. 2022, arXiv:2205.10770](https://arxiv.org/abs/2205.10770)) and near-duplicates in training data ([Lee et al. 2021, arXiv:2107.06499](https://arxiv.org/abs/2107.06499)).

## Recipe: rows of known steps

1. Replay the exact training rows of chosen steps from the data pipeline, and validate the replay against a statistic the run logged per step (a document-length histogram, a token count), not only against row indices. Say whether a checkpoint saved at step `k` includes the update of step `k`.
2. Pick control rows from steps after every evaluated checkpoint: the same mix, never seen by any checkpoint you score.
3. Score each row set at the checkpoint of interest `c` and at a base checkpoint `b` before the rows' step, as per-document mean losses on the training loss mask.
4. Report the paired gap `[L_c(rows) - L_b(rows)] - [L_c(ctrl) - L_b(ctrl)]` with documents resampled within each set (`memorization.py gap`, `paired_gap`). Each set's own difficulty cancels in its change since the base, and the control removes what every document gained.
5. Check the built-in null: for a checkpoint before the rows' step the gap must be zero within its interval. Score the rows of several steps at several checkpoints to get the gap against lag (steps since training), and compare its build-up with the share of the batch's gradient that momentum has applied by each lag (`momentum_applied_share`, exact for updates linear in the momentum buffer, a guide for orthogonalized or normalized updates).
6. If the run keeps weight averages, score an average and the raw checkpoint of the same step on the same rows: the average's gap relative to never-seen rows shows how much of the recency-specific memorization averaging removes.

## Recipe: exposure dips in eval histories

1. Flag held-out documents whose loss drops sharply in one checkpoint interval and partly stays down afterwards (`trajectories.md`, jumps and out-of-sample persistence).
2. Replay the training rows of that interval and of a control interval of equal length, read only segments from the document's own source, and score each segment by the share of the document's distinct long n-grams it contains (`ngram_share`, `best_share`; 13-token n-grams are long enough to make chance matches rare).
3. Report the best share in the drop interval against the control interval for every flagged document, with a sign test across documents (`sign_test`).

## Pitfalls

- Level gaps between different row sets of the same mix differ by far more than the memorization effect from composition alone; never compare raw losses of two row sets without the paired base.
- The paired interval widens with the distance between the base and the measured checkpoint; use the closest base before the rows' step.
- A weight average whose window spans the rows' step mixes members that saw the rows with members that did not, which smears the recency structure.
- Replays are slow far from a saved data-loader state: plan them in long consecutive runs from the nearest saved state, free each step's row plan after reading it, and bound the number of parallel readers on a shared filesystem.
- Training loss is measured before each step's update, so it does not show this effect; any metric computed on recently trained data (or data overlapping it) does.
