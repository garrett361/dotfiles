# Short convolution kernels

Some layers, often just before linear attention or state-space layers, mix each channel with its own values at the last few tokens: a short causal depthwise convolution, with a few weights (taps) per channel. Use this to classify what each channel's filter does: pass the current token, shift by one, delay, smooth or difference.

## Recipe

1. Save the depthwise weight as `[C, k]` or `[C, 1, k]`, upcast to float32. Check the tap order: a causal `Conv1d` with `k - 1` left padding applies the last tap to the current token; pass `--newest-first` if your layout is reversed. Verify once by convolving a unit impulse with one channel's kernel and checking where the response appears.
2. Run `uv run --script scripts/conv_kernels.py w.npy --save metrics.npz`. It prints the class counts with their share of channels, per-class means of lag, effective taps, DC gain, sign coherence and band shares, and how kernel energy spreads over lags.
3. Compare checkpoints or layers by the class shares and the continuous metrics, not the classes alone.
4. Before calling a channel's filter important, ablate it (zero its kernel or replace it with an identity tap) and measure the loss change against random channels.

## Pitfalls

- Class thresholds (`--single`, `--difference`) are conventions. Report the continuous metrics beside the classes, and check that conclusions survive a nearby threshold.
- The weight alone is not the layer's behavior when inputs are normalized per channel upstream or an activation follows the convolution; a difference filter feeding a SiLU passes only one sign of change.
- Band shares are per channel and scale free; the DC gain carries the scale and sign. A channel with large energy but near-zero DC gain removes the slowly varying part of its input.
- All-zero channels have no shape; the CLI drops and counts them.
