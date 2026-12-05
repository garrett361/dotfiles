# Attention heads

Use this when you want to characterize what each attention head attends to (local, previous token, sink, long range), find induction or copy heads, or describe a linear-attention layer's memory. `scripts/attention.py` implements the pattern statistics and the induction evaluator; its module docstring documents them.

## Pattern statistics

1. Capture `q` and `k` for one layer exactly as the attention kernel sees them: after rotary embedding and any q/k normalization, per document (`[T, H, Dh]` and `[T, H_kv, Dh]`). If the kernel takes packed sequences, split at the document boundaries first.
2. Run `head_stats(q, k)` per document; it samples query positions (skipping the first 16 by default) and returns one value per head for entropy, normalized entropy, mean distance, self, previous-token, local, far and sink mass, and the largest logit and log-sum-exp. Average over documents and resample documents for intervals (`statistics.md`).
3. If the kernel adds anything to the logits (sliding windows, soft caps, sink logits, ALiBi), compute the probabilities yourself and call `pattern_stats(probs, positions, logits=...)` instead.
4. Read heads by their dominant mass: previous-token heads (previous-token mass near 1), sink heads (sink mass near 1, often used as a no-op), local heads (mass within a short window), and broad heads (normalized entropy near 1). The largest logit and log-sum-exp flag heads at risk of overflow or saturation.

## Induction and copying

1. Build `tokens, start = repeated_span_batch(B, span, distance, vocab, prefix=(bos,))`: random spans repeated `distance` tokens later. Use two or three distances, short and long.
2. Run the model on `tokens`, capture `q` and `k` per layer, compute `probs = softmax(causal_logits(q, k, positions))` at `positions = repeat_positions(start, span)`, and score `induction_scores(probs, positions, distance)`: the mass on the token after the earlier copy, against the uniform baseline.
3. Score the model with `copy_scores(logits, tokens, positions)`: greedy next-token accuracy and NLL inside the repeat. A model that copies well but has no single head with high induction mass spreads the mechanism over heads.
4. Confirm a candidate induction head causally: ablate it (`hooks.md`) and measure the copy accuracy drop against ablating random heads of the same layer.

## Linear attention and recurrent layers (workflow)

- Effective memory length: for a per-step log-decay `g` (state multiplied by `exp(g)` each step), information decays as `exp(-n / tau)` after `n` steps with `tau = 1 / |g|`. Report the distribution of `log tau` over channels and tokens, and the fraction of channels with `tau` above a few context lengths of interest. Recompute `g` from the layer's inputs with its own gate parameters, and validate against the kernel's output once.
- State rank: run the layer on a fixed-length prefix, take the final state matrix `[D_k, D_v]` per head, and report its participation ratio and entropy rank (`spectra.py`'s `weight_spectrum`). Compare only at equal prefix length, since the rank grows with the number of tokens written.

## Pitfalls

- Pooling queries across documents in a packed sequence lets queries see other documents' keys; compute per document.
- Far-range mass is zero by construction at queries closer to the start than the range; restrict that statistic to late queries (pass `positions`) and say which.
- Sink mass at position 0 depends on what sits there (a beginning-of-sequence token or not); keep it fixed across compared runs.
- Mean ablation exaggerates attention effects, and zero ablation of a head that writes a large constant is off-manifold; use a constant (mean-output) control for sink heads and report both.
- Random-token spans are off-distribution; confirm induction heads on natural repeated text (repeated names or code identifiers) before generalizing.
- Skip the first tokens of each repeat (`skip` in `repeat_positions`): a head cannot yet know it is inside a copy.
