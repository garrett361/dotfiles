# Attention heads

An attention head lets each token read from earlier tokens, weighting them by an attention pattern. Use this to describe where each head looks: nearby tokens, the previous token, far back, or a sink (a fixed position, here the first token, that heads attend to when they have nothing useful to read). It also finds copy heads (induction heads), which spot an earlier occurrence of the current token and predict the token that followed it, and describes the memory of linear-attention layers, which keep a fixed-size running state instead of attending to every earlier token. Background: induction heads ([Olsson et al. 2022, arXiv:2209.11895](https://arxiv.org/abs/2209.11895)), attention sinks ([Xiao et al. 2023, arXiv:2309.17453](https://arxiv.org/abs/2309.17453)) and linear attention ([Katharopoulos et al. 2020, arXiv:2006.16236](https://arxiv.org/abs/2006.16236)).

## Pattern statistics

1. Capture `q` and `k` for one layer exactly as the attention kernel sees them: after rotary embedding and any q/k normalization, per document (`[T, H, Dh]` and `[T, H_kv, Dh]`). If the kernel takes packed sequences, split at the document boundaries first. Post-norm q and k are usually internal to the attention module's forward, so no module hook reaches them: wrap the instance's method that passes them to the kernel (record, then call the original; restore in `finally` and check the wrapper ran, `hooks.md`), and compute the statistics inside the wrapper per document instead of storing `[T, H, Dh]` tensors.
2. Run `head_stats(q, k)` per document; it samples query positions (skipping the first 16 by default) and returns one value per head for entropy, normalized entropy, mean distance, self, previous-token, local, far and sink mass, and the largest logit and log-sum-exp. Average over documents and resample documents for intervals (`statistics.md`).
3. If the kernel adds anything to the logits (sliding windows, soft caps, sink logits, ALiBi), compute the probabilities yourself and call `pattern_stats(probs, positions, logits=...)` instead.
4. Read heads by their dominant mass: previous-token heads (previous-token mass near 1), sink heads (sink mass near 1, often used as a no-op), local heads (mass within a short window), and broad heads (normalized entropy near 1). The largest logit and log-sum-exp flag heads at risk of overflow or saturation.

## Induction and copying

1. Build `tokens, start = repeated_span_batch(B, span, distance, vocab, prefix=(bos,))`: random spans repeated `distance` tokens later. Use two or three distances, short and long. For short distances, pack many repeat documents into each row with document boundaries, as training packs documents, and score per document: it cuts the forward passes per intervention arm many-fold.
2. Run the model on `tokens`, capture `q` and `k` per layer, compute `probs = softmax(causal_logits(q, k, positions))` at `positions = repeat_positions(start, span)`, and score `induction_scores(probs, positions, distance)`: the mass on the token after the earlier copy, against the uniform baseline.
3. Score the model with `copy_scores(logits, tokens, positions)`: greedy next-token accuracy and NLL inside the repeat. A model that copies well but has no single head with high induction mass spreads the mechanism over heads.
4. Confirm causally with groups: zero the top `N` heads by induction score for several `N` (selected on one half of the documents, scored on the other), against `N` random heads matched by layer, five draws per `N`; when a layer lacks enough non-top heads, draw the rest from other layers of the same type and say so. Add a keep-only arm (only the top `N` heads left, against `N` random ones) for sufficiency. Single-head ablations understate a redundant circuit (group effects can be several times the sum of single effects), and the induction-score rank of a head need not be its causal rank.
5. If no head has high previous-token mass, look for the previous-token step outside attention: short causal convolutions, recurrent or linear-attention layers, token-shift mixing. Zero each candidate layer (or only its lag-1 convolution taps) and score the first and second copy of the repeat probe: a layer that raises only the second-copy loss supplies the induction heads' keys. Recheck at more than one checkpoint, since the circuit can move between layers during training.

## Linear attention and recurrent layers (workflow)

- Effective memory length: for a per-step log-decay `g` (state multiplied by `exp(g)` each step), information decays as `exp(-n / tau)` after `n` steps with `tau = 1 / |g|`. Report the distribution of `log tau` over channels and tokens, and the fraction of channels with `tau` above a few context lengths of interest. Recompute `g` from the layer's inputs with its own gate parameters, and validate against the kernel's output once.
- State rank: run the layer on a fixed-length prefix, take the final state matrix `[D_k, D_v]` per head, and report its participation ratio and entropy rank (`spectra.py`'s `weight_spectrum`). Compare only at equal prefix length, since the rank grows with the number of tokens written.

## Pitfalls

- Pooling queries across documents in a packed sequence lets queries see other documents' keys; compute per document.
- Far-range mass is zero by construction at queries closer to the start than the range; restrict that statistic to late queries (pass `positions`) and say which.
- Sink mass at position 0 depends on what sits there (a beginning-of-sequence token or not); keep it fixed across compared runs.
- Zero ablation of a head that writes a large constant is off-manifold; for sink heads add a constant (mean-output) control and report both. Mean ablation of heads: `ablations.md`.
- Random-token spans are off-distribution; confirm induction heads on natural repeated text (repeated names or code identifiers) before generalizing.
- Skip the first tokens of each repeat (`skip` in `repeat_positions`): a head cannot yet know it is inside a copy.
