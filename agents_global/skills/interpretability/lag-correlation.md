# Gradient lag correlation from the momentum buffer

A momentum optimizer keeps a running, decaying sum of past gradients (the momentum buffer). Comparing the buffer's size with the current gradient's size says, for one group (one named parameter across layers, such as the query projection weight of every attention layer, not an optimizer parameter group), whether consecutive gradients point the same way, are unrelated, or flip back and forth: the gradient lag correlation `lag_corr` is +1 when every gradient repeats the last, 0 for independent gradients and -1 for perfect step-to-step alternation. It needs only the squared norms of the buffer and of the gradient, which are cheap to log. Use it to monitor which groups oscillate (as at the edge of stability, [Cohen et al. 2021, arXiv:2103.00065](https://arxiv.org/abs/2103.00065)) or carry a persistent direction, before measuring signal share and weight motion with `update-noise.md`. Its identity is the variance of an exponentially weighted average of an autocorrelated series ([Zhang 1998, doi:10.1080/00401706.1998.10485479](https://doi.org/10.1080/00401706.1998.10485479)). Functions are in `scripts/update_noise.py`.

## Derivation

The buffer weights a gradient `j` steps old by `beta^j = exp(j ln beta)`, about `exp(-j (1 - beta))` for `beta` near 1, so it forgets on a scale of `1 / (1 - beta)` steps (its memory). Assume the gradient statistics are steady over a few memories: `E|g|^2 = sigma^2` and `E[g[t] . g[t-k]] = sigma^2 rho_k`, with `rho_k` the lag-`k` correlation.

```
m[t]     = beta m[t-1] + g[t] = sum_{j>=0} beta^j g[t-j]                        (heavy-ball buffer)
E|m|^2   = sum_{i,j>=0} beta^(i+j) E[g[t-i] . g[t-j]]
         = sigma^2 [ sum_i beta^(2i) + 2 sum_{k>=1} rho_k sum_i beta^(2i+k) ]    (split i = j from |i - j| = k)
         = sigma^2 (1 + 2 S) / (1 - beta^2),    S = sum_{k>=1} beta^k rho_k
E[m . g] = sum_j beta^j E[g[t-j] . g[t]] = sigma^2 (1 + S)
E[m[t-1] . g[t]] = sum_j beta^j E[g[t-1-j] . g[t]] = sigma^2 S / beta

ratio = E|m|^2 / E|g|^2                = (1 + 2 S) / (1 - beta^2)
cos   = E[m . g] / sqrt(E|m|^2 E|g|^2) = sqrt(1 - beta^2) (1 + S) / sqrt(1 + 2 S)    (expected, not a mean cosine)
pull  = E[m[t-1] . g[t]] / sqrt(E|m|^2 E|g|^2) = sqrt(1 - beta^2) S / (beta sqrt(1 + 2 S))    (pull-back, sign of S)

independent   rho_k = 0       S = 0                       ratio_noise = 1 / (1 - beta^2), cos_noise = sqrt(1 - beta^2)
identical     rho_k = 1       S_max = beta / (1 - beta)   ratio = 1 / (1 - beta)^2
alternating   rho_k = (-1)^k  S_min = -beta / (1 + beta)  ratio = 1 / (1 + beta)^2

ratio / ratio_noise    = 1 + 2 S              linear in S, keeps its sign
(cos / cos_noise)^2    = 1 + S^2 / (1 + 2 S)  rises for either sign, second order in small S

r = ratio / ratio_noise,  r_max = (1 + beta) / (1 - beta),  r_min = (1 - beta) / (1 + beta),  r_max r_min = 1
lag_corr = ln r / ln r_max                    +1 identical, 0 independent, -1 alternating
lag_corr ~ 2 S / ln r_max  near S = 0         same slope for either sign
ratio >= 0, so S = (r - 1) / 2 >= -1/2       for any ratio, steady or not

EMA buffer  m[t] = beta m[t-1] + (1 - beta) g[t]:  ratio scales by (1 - beta)^2
            ratio_noise = (1 - beta) / (1 + beta);  cosines, S and lag_corr unchanged
```

For steady statistics, `lag_corr` of `E|m|^2 / E|g|^2` lies in [-1, 1]: `1 + 2 S = sum_k beta^|k| rho_k` is `P(w) = (1 - beta^2) / (1 - 2 beta cos w + beta^2)` averaged over frequency `w` with the gradient's normalized power spectrum as weights, and `P` lies between `r_min` and `r_max`. Single readings, and averages of per-reading values, can fall outside (pitfalls). The signal-plus-noise model of `update-noise.md` is one case: `S = rho (a - 1) + (1 - rho) beta c`. An AR(1) gradient stream with lag-1 correlation `phi` has `S = beta phi / (1 - beta phi)`. `1 + 2 S` is a momentum-discounted form of twice the integrated autocorrelation time of Markov chain Monte Carlo ([Sokal 1997, doi:10.1007/978-1-4899-0319-8_6](https://doi.org/10.1007/978-1-4899-0319-8_6)), and the closest optimizer precedent uses the same beta-weighted gradient autocorrelation, through `E[m . g]`, to choose beta ([Lee and Lee 2025, arXiv:2512.06370](https://arxiv.org/abs/2512.06370)).

## Lag-1 and the pull-back cosine

Under steady statistics, `lag_corr`, the logged cosine `cos(m[t], g[t])` and the pull-back cosine `cos(m[t-1], g[t])` are all functions of `S`, so between them they carry one number. Only the lag-1 cosine `cos(g[t-1], g[t])` (pooled over the group and window like `lag_corr`, it reads `rho_1`) adds information: how `S` is spread over lags. A step-by-step zig-zag `rho_k = (-a)^k` has `rho_1 = -a` and `S = -a beta / (1 + a beta)`, both negative. A slower swing `rho_k = A cos(2 pi k / P)` has `S = A Re(z / (1 - z))` with `z = beta exp(2 pi i / P)`; at `beta = 0.95` and `P = 6` it reads `rho_1 = +A / 2` against `S = -0.45 A`, so the gradient turns against the buffer over a few steps, not from one step to the next. Lag-1 needs a copy of the previous step's gradient (in bfloat16, 2 bytes per element, which moves the cosine by at most `2^-8`); the other three need only norms and one dot product.

The pull-back needs no extra state. With `c = 1` for a heavy-ball buffer and `c = 1 - beta` for an EMA buffer, `beta m[t-1] = m[t] - c g[t]`, so from the logged `|m[t]|`, `|g[t]|` and `cos(m[t], g[t])`, with `q = |m[t]| / |g[t]|`:

```
cos(m[t-1], g[t]) = (q cos - c) / sqrt(q^2 - 2 c q cos + c^2)      per reading (pullback_cos)
S                 = sum m[t] . g[t] / (c sum |g[t]|^2) - 1         pooled over the group and window
```

It re-expresses `S` per reading with its sign, not new information. Its sign, though, needs no steady statistics: `E[m[t-1] . g[t]] = 0` for uncorrelated gradients of any sizes, so norm drift and spikes cannot push it either way (pitfalls). Where `q cos` is close to `c`, rounding of the logged values can flip it; recompute it with each value moved by its rounding bound.

## Recipe

1. Write down the optimizer's conventions as in `update-noise.md` step 1 (an EMA buffer is `buffer="ema"`, `--dampened`). Log the raw buffer, not a bias-corrected one, and skip the first few memories after initialization or a buffer reset.
2. Log, per tensor and step, `|m|^2` of the buffer after the update and `|g|^2` of the gradient it consumed, plus `m . g` for the pull-back cosine (for a sharded tensor, sum the local values and all-reduce). Readings may be sparse (every `K` steps), as long as each pairs the buffer with the gradient of the same step.
3. Read one group at a time. A group is one named parameter across layers: the same parameter in every layer of a chosen depth range, and of one layer type when a model mixes layer types (layers of different types that share a parameter name are separate groups), so its tensors share optimizer, beta, buffer type and shape. Pool the group's tensors and the window's readings alike, then take one log: `lag_corr` of `sum |m|^2 / sum |g|^2` (`pooled_lag_corr` with `(readings, tensors)` arrays; it raises when the tensors' betas or buffers differ), the ratio of expectations the derivation is about, so tensors and steps count by gradient power. Never combine different parameters, weights with biases, different optimizers or different layer types into one reading; a combined view is a separate analysis, not this metric. Per-reading `lag_corr` (`lag_corr_from_ratio`) is for plotting a series, not for averaging: the buffer smooths step-to-step norm fluctuation and the gradient does not, so averaging per-reading values (or ratios) is biased (in the self-test, a fixed-direction stream with lognormal per-step norms reads +0.69 pooled, matching its closed form, and +1.31 as a mean of per-step values).
4. Readings at least a few memories apart are close to independent (the buffer's overlap between them falls as `beta^L`, about `exp(-3)` at three memories). For denser readings use a block bootstrap of `(|m|^2, |g|^2)` pairs with blocks of at least `3 / (1 - beta)` steps. `update_noise.py lagcorr --beta B --norms group.npz --every K` does steps 3 and 4, prints `S` and the cosine it predicts, and picks the block from `K`; `--ratio R ...` (only ratios logged) averages per-reading values and inherits their bias.
5. To check the ratio, or to see which lags carry `S`, sample a fixed random subset of each tensor's gradient elements every step and sum `beta^k rho_k` directly (`s_direct`). For a group with few elements, take the null from synthetic streams of the same size (`gradient_stream`, `momentum_ratios`) rather than from 0.

## Reading it

`lag_corr` describes a group's gradient regime, which mixes batch noise, curvature and step size. It picks candidates for an intervention but cannot judge an intervention's outcome; that takes a fork (Testing an intervention).

- Negative: the gradient tends to reverse within momentum's memory. Causes: step-size overshoot along sharp directions (edge of stability); a restoring force ringing through momentum, which for heavy-ball momentum with step `eta` in a noisy quadratic valley of curvature `h` reads `lag_corr ~ -beta eta h / ((1 - beta^2) ln r_max)` while `eta h` is below about `0.3 (1 - beta)` and falls toward -1 at the stability limit `eta h = 2 (1 + beta)` (self-test); and anti-correlated sampling noise, as when sampling without replacement ([Kühn and Rosenow 2023, arXiv:2306.05300](https://arxiv.org/abs/2306.05300)). A lower learning rate shrinks the first two, not the third; a fork at a lower learning rate or with reshuffled data separates them.
- Near 0: noise-dominated, the candidate case for a per-group change (unless lags cancel, pitfalls).
- Positive: a persistent direction.

## Learning rate for a noise-dominated group

The noise floor is the stationary excess loss that gradient noise holds the weights at under a constant learning rate.

```
progress along the true gradient per step    proportional to eta
noise-floor excess loss                      proportional to eta / B   (SGD noise temperature; SGD-like steps)
```

`B` is the group's batch per step. A lower learning rate shrinks the curvature part of `S` (above) while a persistent slope along flat directions keeps its positive part, so lowering a noise-dominated group's learning rate moves `S` toward 0, not into alternation. The change trades progress along the small signal against the noise floor; McCandlish et al. 2018 give the trade-off's form for plain SGD in terms of the gradient noise scale (`update-noise.md` step 4; their noise scale grows as the learning rate falls, their Appendix C), measured from gradients, not from `S`. Under normalized-step optimizers (orthogonalized or sign-like updates) the `eta / B` scaling does not carry over one-for-one. A later learning-rate decay removes much of the noise floor anyway, while progress lost to a lower learning rate is not recovered, so a gain measured on raw weights during the constant phase can overstate the final gain.

## Testing an intervention

1. Fork from a checkpoint with deterministic data order, change only the candidate group's learning rate (or other knob), replay the same data in every arm, and judge it as in `forks.md` (Judging an intervention): against no-op controls, on raw and averaged weights, through the learning-rate decay. Raw weights at constant learning rate flatter the lower-learning-rate arm, whose weights carry less noise, an advantage the decay or a weight average also gives the other arm.
2. Explain the outcome per group (`weight-averages.md`, with the group as the family): its EMA swap gain (`fwd:FAMILY`) should shrink if the noise floor dropped, and its undo cost (the loss from reverting the group to its raw weights a fixed gap earlier, the gap after the fork and equal in both arms) counts only what was learned within the gap, so it is about 0 for stationary noise and rises when the group now learns something that sticks.
3. `lag_corr` after the change will usually still read about 0 for a noise-dominated group and is not evidence either way.

## Pitfalls

- Only the endpoints and 0 of `lag_corr` are exact; values in between depend on beta, so the same gradient correlation reads differently under different momentum factors. Compare groups with the same beta, or recompute a model-based reading from the logged sums (the share of alternating or persistent gradient energy, `S / |S_min|` or `S / S_max`, assumes a mixture with noise; `(r - 1) / (beta (r + 1))` assumes correlations decaying geometrically with the lag).

- Changing gradient norms bias it, because each reading divides by its own step's `|g|^2` while the buffer holds older steps. Step-to-step fluctuation biases per-reading averages (recipe step 3); drift and spikes bias even the pooled value. Independent gradients whose norm grows by a factor `exp(gamma)` per step read `ratio = 1 / (1 - beta^2 exp(-2 gamma))`, so `lag_corr ~ -2 gamma beta^2 / ((1 - beta^2) ln r_max)`: rising norms read negative, falling norms positive (learning-rate warmup and decay change norms too). A one-step spike by a factor `K` makes that step's buffer mostly the spike, so it reads near `ln(1 - beta^2) / ln r_max` (toward -1, more so as beta nears 1), and the following steps read high for about `ln(K^2 (1 - beta^2)) / (2 ln(1 / beta))` steps, above +1 only when `K^2 (1 - beta^2) > r_max - 1`. Flag spikes in `|g|^2` first (`bootstrap.py spikes`) and drop a few memories after each.
- Pooling unlike tensors breaks the reading, which is why a group is one named parameter (recipe step 3): if one tensor whose norm swings step to step holds most of a pooled sum's gradient energy (a scalar gain among large matrices), the ratio follows that tensor's norm swings rather than any gradient correlation, and tensors under different betas have no single noise level `ratio_noise` to compare against.
- Readings far apart in momentum's memory can still correlate when S itself drifts (early in training); check the lag-1 correlation of the readings and use a block bootstrap when it is clearly positive.
- Gradient clipping biases it when the logged gradient norm is taken before clipping: the buffer accumulates clipped gradients while the ratio divides by the unclipped size, so clipped steps read too negative. Use post-clipping norms, or divide each step's clip factor back out, and treat windows where clipping is active with care.
- 0 means no net momentum-weighted correlation, not independence: negative short lags and positive long ones (an alternation on top of a persistent signal, `masking_lag1` in `update-noise.md`) can cancel. `s_direct` on sampled gradients shows the lag profile and separates them; the lag-1 cosine alone can miss slow ringing.
- The logged cosine is blind to the sign of `S` (Derivation); read the ratio or the pull-back cosine.
- A positive reading whose pull-back is near 0 or negative (well below the `pull` its `S` predicts) is a gradient spike or falling gradient norms between sparse readings, not agreement: the buffer still holds the larger old gradients, which inflate `|m|^2 / |g|^2`, while the pull-back's expectation does not respond to norms. Count a positive reading as agreement only when its pull-back is clearly positive too, or compare `S` from the ratio with `S` from `sum m . g` (Lag-1 and the pull-back cosine): only the ratio responds to norms.
- The logged lag-1 is roughly the expected gradient's lag-1 times `1 -` the noise share of the step gradient (`B_simple / (B + B_simple)` for a batch of `B`, `noise-scale.md`), because independent noise adds to the squared norms but not to the cross-step dot product. A noisy group reads near 0 even when its expected gradient flips every step. For the expected gradient's lag-1, divide the logged dot product by noise-free `|G|^2` from the two-batch estimator; the cross-step product still carries `G[t]`'s response to the previous step's noise, so this is the lag-1 along the trajectory the noise produced.
- Negative `S` is a different question from whether the weights stay put: alternation that momentum averages out can coexist with weights that random-walk. Use the displacement statistics of `update-noise.md` for that.
- `S` measures correlation across steps; the gradient noise scale ([McCandlish et al. 2018, arXiv:1812.06162](https://arxiv.org/abs/1812.06162), `noise-scale.md`) measures noise within one step. A group can be noisy within a step and still have `S` near 0, or alternate with little within-step noise.
- A gradient walk exponent, `ln|sum_{0<=k<K} g[k] / |g[k]|| / ln K` over windows of `K` steps, is about `0.5 + ln(1 + 2 sum_{1<=k<K} (1 - k / K) rho_k) / (2 ln K)` for steady statistics, with `rho_k` here the lag correlations of the unit-normalized gradients: short-range alternation lowers it by an amount that fades only as `1 / ln K`, so over windows of a few hundred steps or fewer it cannot be told from a restoring force. Use the slope of `ln|sum|` between two window lengths both well past the gradient correlation time, where a constant short-range factor cancels.
- Weight displacement exponents read at lags of only a few memories are biased upward by momentum; `update-noise.md` has the null (`displacement_null_exponent`).
