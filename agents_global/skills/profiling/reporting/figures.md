# Trace figures for PRs

Covers generating, laying out, captioning and embedding before/after trace figures for PRs (`scripts/timeline_figure.py`); read this when a perf mechanism is visual (a removed compute gap, new overlap, fewer or shorter kernels in a region).

## Timeline figure recipe

Models: prime-rl PR #3638's reduce-scatter overlap figure, and PR #3645's RoPE figure (the preferred layout:
two left-aligned timelines plus a per-category delta panel).
- One panel per arm, stacked, sharing a time axis in milliseconds.
- Rows per stream of interest: `scripts/timeline_figure.py` draws the main compute stream, plus a communication row with `--comm-kernel REGEX`.
- The communication row defaults to FSDP's backward reduce-scatters; for the forward all-gathers pass `--comm-kernel nccl --comm-step-marker forward --launch-annotation '^FSDP::all_gather \(' --comm-row-label all-gather`.
- Align both arms at the start of the region that changed, at t = 0, and mark where the region ends in each
  arm (see "What reads well").
- Color by category, name the region (`--region-label`, shown with its length on each panel), and annotate
  the saved time with an arrow and its size. Pick a window that contains the region's end in every arm, or
  the arrow and its label fall outside the plot.
- The #3645 figure, as a starting point:

  ```bash
  uv run --script scripts/timeline_figure.py --out fig.png --window -2 100 \
    --anchor-annotation "FSDP::all_gather_copy_out (model.layers.2)" \
    --end-annotation "FSDP::all_gather_copy_out (model.layers.2._checkpoint_wrapped_module.mlp.router)" \
    --region-label "attention block" --anchor-label "the start of layer 2's forward, rank 0" \
    --trace "Before: main (<sha>)=<before>/trace_0.json.gz" --trace "After: this PR (<sha>)=<after>/trace_0.json.gz" \
    --category "torch.cat:CatArrayBatchedCopy:#d55e00" --category "fused RoPE kernel:^_mla_rope:#009e73" \
    --category "GEMM:^nvjet|^(?!.*rmsnorm).*cutlass:#0072b2" --category "elementwise / copy:elementwise|copy|Functor:#e69f00" \
    --title "<model>, <scale and shared settings>, rank 0, main GPU stream"
  ```
- Title states model, scale, and the setting shared by both arms; each panel's subtitle states the arm and
  its headline metric.
- The x-axis label names the anchor, rank, and step.
- For host stalls lasting seconds (JIT recompiles, syncs): align at the step start (`scripts/timeline_figure.py` without `--anchor`; `--step-index` picks a step that stalls in one arm only), window the whole step, and shade idle gaps with `--annotate-gaps`, which names the CPU op the host was inside. Back the cause with evidence outside the trace (e.g. compile-cache file mtimes vs step end times).

## What reads well

- The per-category delta bar panel (after minus before, main-stream kernel time per step) is the most
  readable part: keep it by default (see "Embedding in a PR" for when to caveat or drop it).
- Align timelines at the start of a region (e.g. `--anchor-annotation "FSDP::all_gather_copy_out
  (model.layers.N)"` for a layer's forward) with a window starting near 0, so every arm is left-aligned and
  the saving shows as a shorter bar. Mark the region's end with `--end-annotation` (e.g. the layer's
  `mlp.router` copy-out ends its attention block) to get per-arm lengths and a difference arrow.
- Don't align at a kernel inside the region (e.g. the attention kernel): the axis runs negative and the
  saving shows up as a ragged left edge, which confused the reader.

## Supporting table

Put untraced timing (median, min/max) next to the figure, plus per-category kernel-time deltas from the
trace. The figure explains the mechanism; the untraced numbers are the claim.

## Embedding in a PR

- Add the PNG to the PR branch in its own commit, then remove it in the next commit, so a squash merge
  leaves it out of `main`. Reference it by a raw GitHub URL pinned to the adding commit's full SHA, as #3638
  did: `https://raw.githubusercontent.com/<org>/<repo>/<sha>/<path>.png`. In a private repo that URL 404s for
  viewers; use `https://github.com/<org>/<repo>/blob/<sha>/<path>.png?raw=true` instead. No manual upload step for the user,
  and no amending (the URL stays valid as long as the adding commit is in the pushed history).
- GitHub renders only images hosted on GitHub, so the image shows once those commits are pushed. Pushing
  needs the user's explicit approval; until then, write the URL into `PR.md` and say it goes live on push.
- Don't let a figure mislead. If the delta panel shows a per-rank effect that does not reach step time (e.g.
  under context parallelism, rank 0 saves kernel time while the slowest rank sets the step), usually keep it
  and say so in the caption; drop it (`--no-delta`) only when it is really non-representative of the change.
- Link the exact before and after commits, and the config used, as GitHub URLs.

## Captions

Start with `**Figure:**`. Keep it to the PR description's level: a reader skims it to get the point, not to
audit the setup.
- One or two sentences: what the figure shows, then the one takeaway, in plain words.
- Name only what the reader must find: the one bar or shading that carries the point, by color and position.
- Leave out what the figure already says. Rank, step, alignment anchor and axis meaning belong in the
  figure's title and axis labels; setup details belong in the PR text or table, not the caption.
- No unexplained jargon. If the caption needs a term like "hook" or "queue", it is explaining a mechanism
  that belongs in the description's prose.

Example, for a before/after per-layer timeline:

> **Figure:** one layer of backward at a production shape (`ep=8`, 16k tokens/GPU, full activation
> checkpointing), before and after this PR. The expert reduce-scatter (orange, top row) finishes while the
> next layer is still recomputing, well before anything waits on it, so dropping to cap 1 adds no stall.
