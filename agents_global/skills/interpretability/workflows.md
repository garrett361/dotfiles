# Format-specific workflows

Use this when loading model state for an investigation: reading a few tensors (weights or optimizer moments) from a large checkpoint, finding rows the optimizer never touched, swapping parameters between checkpoints, attributing a gain's gradient to token positions, checking that a loader reproduces the model, or building a probe set that every arm shares.

## Recipe

1. Build each checkpoint with the configuration it was trained under: architecture or numerics options can change during a run, and a later configuration may load an earlier checkpoint without error and behave differently. Read each checkpoint's configuration from the file saved beside it, not from a summary of the run's history, and diff those files across checkpoints to list the forms (options that change the forward define a new form; options applied only by the optimizer do not). Use code new enough to build the newest form and confirm it still builds every earlier one, and validate one checkpoint per form (step 2).
2. Reproduce a known evaluation loss on a known batch within tolerance before any intervention. A mismatch points to a wrong configuration, weights silently left at initialization by a non-strict load, a dtype difference or a tokenizer mismatch.
3. Sample the probe documents once with a recorded seed and rule, save their token ids and document ids, and reuse the file for every checkpoint and arm. Use equal-length documents when comparing positions, and keep a held-out split for measuring what was selected on the first (`statistics.md`). When a claim is about the training distribution, use held-out documents and match the mixture: pick source `s` with probability proportional to `w_s / L_s`, where `w_s` is its mixture weight and `L_s` its mean document length after a length cap, so that tokens arrive in proportion `w_s`. Cap every document's length so none dominates a cluster or the sample, and record the cap and any sources without held-out data, with their weights.
4. To inspect a few tensors, read the checkpoint's metadata and load only those entries (next section) rather than the full checkpoint.

## Reading a few tensors without loading everything

- `torch.distributed.checkpoint` directory: `reader = FileSystemReader(path)` and `meta = reader.read_metadata().state_dict_metadata` list every key with its shape and dtype (`meta[key].size`, `meta[key].properties.dtype`); nested state is flattened to dotted keys, and non-tensor entries appear as `BytesStorageMetadata`. Load only chosen keys by passing preallocated tensors: `state = {key: torch.empty(meta[key].size, dtype=meta[key].properties.dtype)}`, then `dcp.load(state, storage_reader=reader)`, which reads only those entries (in a single process without a process group it warns and loads locally).
- safetensors: `with safe_open(path, framework="pt") as f:` gives `f.keys()`, `f.get_tensor(name)`, and `f.get_slice(name)[rows]` to read part of one tensor.

## Optimizer moments vs weight decay

Adam(W) stores, per parameter, the first moment `m` and second moment `v` of the gradient, and the step count `t`. The bias-corrected update direction is `m_hat / (sqrt(v_hat) + eps)` with `m_hat = m / (1 - beta1^t)` and `v_hat = v / (1 - beta2^t)`, and decoupled weight decay adds `wd w`, so one step changes the weight by `-lr (m_hat / (sqrt(v_hat) + eps) + wd w)`. Compare the two terms entry by entry: an entry where they cancel is in equilibrium between gradient pressure and decay, and its value is set by that balance rather than by the gradient alone. Take `lr`, `beta1`, `beta2`, `eps` and `wd` from the run's configuration at that step.

## When a sparse row last got a gradient

For a row that is rarely updated (a rare token's embedding, a seldom routed expert) under Adam(W), suppose one gradient `g` at step `s` and none since. The first moment decays by `beta1` per step and underflows to the smallest subnormal floats a few hundred steps later, so ratios built on it (such as `m^2 / v`) become meaningless; the second moment decays more slowly and stays usable much longer. Under AdamW, first divide out the decoupled decay, `(1 - lr wd)^steps` over the span, so that only the gradient's part of the motion remains. The row's displacement after `s` is `sum_k lr (1 - beta1) beta1^k |g| / (sqrt((1 - beta2) beta2^k) |g| + eps)` per element, which depends on `|g|` only through `eps`, so it identifies `|g|` only for gradients small next to `eps`. With `|g|` from that displacement between two checkpoints bracketing `s`, the second moment at a later step `t`, `v = (1 - beta2) beta2^(t - s) g^2`, gives `t - s`. Check with a second checkpoint: both must give the same `s`. Earlier gradients within a few `1 / (1 - beta2)` steps before `s` are still in the second moment and bias the date early.

## Rows the optimizer never touched

With Adam(W) and no weight decay, a row (an embedding row, an expert) that never receives a gradient stays bit-identical: zero moments give a zero update. Hash each row's raw bytes per checkpoint (an integer dot product of its int32 view with fixed random int64 weights) and intersect the sets of unchanged rows, without holding two checkpoints in memory. With weight decay the row shrinks geometrically instead: compare its ratio to the earlier row with `(1 - lr wd)^steps`. Check the frozen rows against the init distribution (their norms should match it).

## Swapping parameters between checkpoints

To replace a subset of a loaded model's parameters with another checkpoint's (a family swap, an average's weights), take the model's full state dict, overwrite the chosen entries in place, and set the full dict back: a partial dict can trip load hooks of packed or fused parameters. Verify with a round trip: replacing everything from checkpoint B reproduces B's known evaluation, and replacing everything back reproduces the first pass exactly. Clear caches keyed by tensor identity afterwards (Pitfalls).

## Per-token gradient of the loss on a per-channel gain

A norm's gain `gamma[c]` multiplies the normalized input `xhat[t, c]` at every position, so the batch gradient splits exactly by position: `dL/dgamma[c] = sum_t (dL/dy[t, c]) xhat[t, c]`, where `y = xhat gamma` is the norm's output. Record `y` in a forward hook, call `y.retain_grad()`, run the backward pass, and take `y.grad[..., c] * y[..., c] / gamma[c]` as each position's contribution. Check that the contributions sum to `gamma.grad[c]`. Through attention, a position's contribution includes the gradient from other tokens' losses, so this splits the batch gradient by position, not by each token's own loss.

## Pitfalls

- Key names depend on how the checkpoint was written: list them and match by parameter name rather than guessing a pattern.
- A tensor-wide norm hides single extreme entries; report per-entry maxima too.
- After reloading weights in place, clear any cache keyed by tensor identity or data pointer.
