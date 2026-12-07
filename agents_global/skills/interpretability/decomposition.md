# Decomposing a channel into its writers

Use this when a residual-stream channel takes unusual values and you want to know which components wrote it, or which upstream writes drive one MLP neuron. Background: the residual stream as the sum of every earlier component's write (Elhage et al. 2021, "A Mathematical Framework for Transformer Circuits", not on arXiv), and massive channels that stay nearly constant and act as biases ([Sun et al. 2024, arXiv:2402.17762](https://arxiv.org/abs/2402.17762)).

## Recipe

The residual stream entering layer `L` is the embedding plus every earlier sublayer's output (attention and MLP), each multiplied by its write gate when the architecture gates writes into streams. So channel `c` decomposes exactly into per-writer terms.

1. Capture each writer's contribution at channel `c` (`capture(module, fn=lambda t: t[..., c].float().cpu())`, times the gate if there is one) and the residual at channel `c` entering layer `L`, on the same tokens. With several parallel residual streams, decompose each stream on its own: when a sublayer writes `stream[s] += gate[s] block_output`, writer `k`'s term in stream `s` is its block output times its write gate for `s`, with no cross-stream term.
2. Run `decompose(components, total, mask)`, or save the components to an `.npz` and run `uv run --script scripts/decompose.py COMPONENTS.npz TOTAL.npy`.
3. Require closure at rounding level. A larger gap means a missing writer: a bias, a scaled skip connection, a gate, or a norm applied to the residual itself.
4. Read the signed shares: `sum sign(total) c_k / sum|total|`, which sum to 1 under closure. A negative share opposes the channel's value. Group shares by layer or component type, and put intervals on them by resampling documents (`statistics.md`).

## First-order upstream attribution through a gated MLP

A gated MLP neuron computes `h = act(g) u`. With the input norm's per-token scale held fixed, `g` and `u` are linear in the residual, so each upstream write's part of them follows from the weights (`preactivation_parts`). When the block reads a gated mix of several normalized streams, hold every stream's norm scale and the read gates (which depend on the input too) at their recorded values, and check that the reconstruction matches the captured block input before attributing. `gated_mlp_attribution` then gives each part's first-order effect `act'(g) u g_k + act(g) u_k` beside the exact effect of removing it, `act(g) u - act(g - g_k)(u - u_k)`.

## Activation-weighted vs weight-only writer ranking

Ranking the units that write channel `c` by weight alone (`|W_down[c, f]|`) measures capacity, not use. The actual write is activation times weight, `h[t, f] W_down[c, f]`: a unit with a modest weight and very large activations on the tokens of interest can dominate, while the largest-weight unit may be quiet there. `writer_ranking` returns both rankings and their top-k overlap.

## Readers of a constant channel

A channel that is nearly constant over tokens acts as a bias for every linear reader of it. For each reader, split its preactivation on real tokens into the part that comes from that channel (its column times the normalized channel value) and the rest, and report each part's mean norm beside its token spread, with per-layer ranges next to medians; a part whose spread is small next to its mean is a bias stand-in. Pair it with zero against mean ablation of the channel's writer: zero far above mean says only the constant matters (`ablations.md`). When explicit biases were added later as biases fitted to the existing model after training, their direction relative to the constant part is largely set by construction; the informative quantities are whether the channel is still written and read afterwards and how the ablation costs change.

## Pitfalls

- First order is reliable only for parts that are small relative to `g` and `u`; for large parts quote the exact removal, and note that first-order terms do not sum to `h`.
- Holding the norm scale fixed gives the direct route only. Removing a large write also changes the scale; measure that with a rerun (`routes.md`).
- A residual accumulated in low precision does not close exactly against an fp32 sum of its components: expect a relative gap near that dtype's rounding, and report it.
- Shares computed on a selected token set (for example the tokens where the channel is extreme) describe that set only; state the selection beside every share.
- Signed shares can exceed 1 when large writers cancel; report the opposing shares too, not only the largest positive one.
