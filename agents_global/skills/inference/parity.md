# Trainer/inference parity

Sources: Thinking Machines, "Defeating Nondeterminism in LLM Inference" (https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/, 2025) and "Zero Train-Inference Mismatch on Tinker" (https://thinkingmachines.ai/news/zero-train-inference-mismatch/, 2026).

## What parity means

Three properties, each stronger than the last:

- Run-to-run determinism: the same batch, at the same shape, gives the same bits every time.
- Batch invariance: one sequence's outputs do not depend on what else is in the batch, how many tokens are processed together, or where its context came from (cache or this pass).
- Trainer/inference parity: for the same weights and token prefix, the sampler's logprob of each token equals, bit for bit, the logprob the trainer's differentiable forward computes. This needs batch invariance on both sides and the same arithmetic on both sides.

Floating-point addition is not associative, so every reduction (a dot product, a norm's sum of squares, a softmax's log-sum-exp, an expert combine) must use one fixed tree, accumulator precision and cast placement for a given token, whatever the batch or chunk. Work can stay parallel across tokens and output channels; only each reduction's order is pinned. For `y[s,d] = W[d,e] x[s,e]`, the reduction over `e` must not change its tiling or split with the number of tokens `S`, which rules out split-K or tile choices keyed on batch size. The cost can be modest: in the 2025 post, 1000 completions of Qwen3-8B on one GPU took 26 s by default, 55 s with unoptimized batch-invariant kernels and 42 s once attention was improved.

## Prefill vs decode

Parity does not require one kernel for both. It requires each token to see the same arithmetic whether its context was computed in this pass (prefill, or the trainer's teacher-forced pass) or read from a cache (decode). For softmax attention: write new keys and values into the cache before attention, so both paths read the same layout, and split the key range into chunks of a fixed number of keys (not a fixed number of chunks chosen from the batch size), merging partial results in a fixed order. Then a decode step at position `p` reduces over keys `0..p` exactly as the full-sequence pass does for row `p`. The trainer does not replay decode token by token; both sides implement one canonical order per op, and the trainer side usually needs changing too.

## Linear attention

Delta-rule linear attention (KDA, GDN and relatives) has two algebraically equal forms. The recurrent form updates a per-head state one token at a time; with `D[s,k] = exp(g[s,k])`:

```text
A[s,k,v] = D[s,k] S[s-1,k,v]
u[s,v] = beta[s] (value[s,v] - key[s,k] A[s,k,v])
S[s,k,v] = A[s,k,v] + key[s,k] u[s,v]
o[s,v] = query[s,k] S[s,k,v]
```

The chunked form rewrites a chunk of `C` tokens as triangular solves and matrix products, then carries the state across chunk boundaries. Training and prefill use the chunked form for speed; decode uses the recurrent one. The two round at different points, so their bits differ, and a higher-precision state does not make them agree. Options:

- Canonical recurrence everywhere: the trainer also runs the token-ordered recurrence. Simple to define; serializes the state update and needs a matching backward.
- Canonical chunks with an incremental evaluator: fix chunk boundaries relative to each document's start, and let decode evaluate the chunked formula for one query row at a time while it keeps the open chunk's keys and values, updating the state with the chunk kernel at each boundary. Costs extra decode arithmetic and buffer space; it must be shown that appending tokens never changes earlier outputs.
- Replaying the sampler's chunk schedule in the trainer: matches one rollout, ties training to the scheduler, so it suits debugging only.

## Invariance is not parity

An engine's batch-invariant mode makes that engine consistent with itself. It says nothing about matching a trainer that uses other kernels, and such modes typically cover only the op families they list (check FP8 paths, MoE backends and linear-attention backends explicitly). Fixed-shape CUDA graphs with padding stabilize shapes within one graph, not across graph sizes or between prefill and decode.

Beyond kernels, both sides must agree on:

- Weights as the forward sees them: dtype, load-time transforms, quantization scales and groups (FP8 only if both sides quantize and accumulate identically).
- The probability definition: soft cap, temperature, then log-softmax in fp32 with the same log-sum-exp order, over the same support (full vocabulary, or a renormalized top-k/top-p set).
- Router details for MoE: whether a balancing bias applies to logits or scores, tie handling, and the order of the weight normalization.
- Parallel layout: expert regrouping, tensor-parallel partial sums and context-parallel state handoffs all change reductions. Start with a fixed layout and add variations once that passes.
- Packing and history: document boundaries and state resets, padding never counted as history.

## Harness

Freeze one checkpoint and teacher-force identical token sequences through: the trainer with gradients on, one-shot prefill, several prefill chunkings, and real decode. Compare fp32 bit patterns of sampled-token logprobs, log-sum-exp at chosen positions, expert ids, and per-layer activations and states, reporting the first diverging layer and position. Cover lengths at and around every chunk and tile boundary, batch permutations, padding, concurrent neighbors, cache hits, multi-turn appends and weight refreshes. Passing means zero mismatched bits at the same policy version, not a small KL or equal argmaxes. Test the backward pass separately; it need not match any inference kernel.

## Alternatives

- Importance-sampling correction: treat the mismatch as off-policy and weight by the ratio of trainer to sampler probabilities, with clipping. Stabilizes training without kernel work, and async RL needs it anyway for policy lag; it hides implementation bugs that parity would expose.
- Routed-expert replay: record each token's experts at sampling time and force them in the trainer. Stops small numeric differences from flipping discrete routing; leaves expert outputs, states and log-sum-exp unmatched.

In the 2025 Thinking Machines experiment, RL without correction collapsed, while both importance weighting and exact parity trained smoothly; their 2026 post adds that parity mainly catches bugs that a nonzero KL hides (cache races, wrong checkpoints, head rounding).
