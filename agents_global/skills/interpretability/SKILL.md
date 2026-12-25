---
name: interpretability
description: Investigate what a trained model's neurons, channels, heads and representations do, with causal interventions and honest statistics, in plain PyTorch and numpy. Use for effective dimensionality, weight spectra, layer similarity (CKA), logit or Jacobian lenses, attention heads, short convolutions, mixture-of-experts routing, hooks and ablation (zero, mean, scale, patch, freeze), direct vs mediated effects, a channel's writers, what text activates a unit, or intervals over tokens, documents or training steps. For performance use the profiling skill; for write-ups, the report skill.
---

# Interpretability

Read only the file a line names; each script's module docstring documents it. Run numpy scripts with `uv run --script scripts/<name>.py` (each CLI takes `--json OUT` to save what it prints); import torch scripts (`hooks`, `lens`, `attention`, `outputs`, `routes`) and `moments` from the project's interpreter with `scripts/` on `sys.path`.

## Representations

- How many directions does an activation cloud, or a linear readout of it, use (even over more tokens than fit in memory), did that change between checkpoints, and is it limited by sample size? `effective-dimensionality.md`, `scripts/effdim.py` (`--compare`, `--curve`), `scripts/moments.py`.
- Does a low effective dimension mean capacity is unused? `effective-dimensionality.md`.
- Is a weight, or a product of low-rank factors, low rank compared with its random init, the difference of two weights noise, or a cloud dominated by an offset or massive channels? `geometry.md`, `scripts/spectra.py`.
- Which layers represent the same tokens alike? `cka.md`, `scripts/cka.py`.
- What does an intermediate layer already predict? `lenses.md`, `scripts/lens.py`.

## Components

- What does each attention head attend to, and which heads copy? `attention-heads.md`, `scripts/attention.py`.
- What does each channel of a short causal convolution do? `conv-kernels.md`, `scripts/conv_kernels.py`.
- How does a mixture-of-experts layer route tokens? `moe-routing.md`, `scripts/moe_routing.py`.
- Which components wrote a residual channel or drive an MLP neuron, and which readers use a constant channel? `decomposition.md`, `scripts/decompose.py`.
- What text activates a unit, without restating the selection? `triggers.md`, `scripts/triggers.py`.

## Interventions and attribution

- Capture, ablate, scale, patch or freeze an activation, or edit a weight a kernel reads directly (sharded too)? `hooks.md`, `scripts/hooks.py`.
- A hook does nothing or differs from the production path, or many units must be swept cheaply on a late sublayer? `hooks.md` (fused kernels, sharded tensors, recomputing only the tail).
- Which ablation (zero, mean, median, resample), against what baseline, scored how? `ablations.md`.
- How much of an effect is direct vs through a norm or other factors? `routes.md`, `scripts/routes.py`.
- What did an intervention do to outputs (loss, entropy, top-1, KL, temperature)? `outputs.md`, `scripts/outputs.py`.

## Training dynamics (overview and shared rules: `training-dynamics.md`)

- Is a parameter family's update signal or noise, and do its weights random-walk, drift or stay held? `update-noise.md`, `scripts/update_noise.py`.
- Do one named parameter's consecutive gradients (across layers) agree, alternate or are independent, as one number from the momentum and gradient norms, and what lag-1 and the pull-back cosine add? `lag-correlation.md`, `scripts/update_noise.py` (`lagcorr`).
- How noisy is one step's gradient (the gradient noise scale), measured from per-rank gradient norms? `noise-scale.md`, `scripts/update_noise.py` (`noisescale`).
- Does a logged series oscillate, locked to the step index or free-running, and which metrics carry it? `periodicity.md`, `scripts/periodicity.py`.
- Are there sharp events in per-document curves, how much motion is net drift, and did a group's rate change suddenly? `trajectories.md`, `scripts/trajectories.py`.
- Which parameter families and depths carry a weight average's (EMA's) gain over the raw checkpoint? `weight-averages.md`, `scripts/weight_average.py`.
- How much has a checkpoint memorized its recent training rows, and how fast does it forget? `memorization.md`, `scripts/memorization.py`.
- Are eval sets contaminated by training text, and how much does it bias their loss? `eval-contamination.md`, `scripts/contamination.py`.
- What do the attempts of a resumed run show as a paired experiment, how noisy is a checkpoint comparison, and how do deliberate forks measure curvature or judge an intervention? `forks.md`, `scripts/forks.py`.
- Why did trainer/sampler mismatch KL rise in an asynchronous RL run (staleness, drift, a few flipping tokens, numerics, or mislabeled versions)? `mismatch-kl.md`.

## Setup and statistics

- Read a few tensors from a checkpoint, swap parameters between checkpoints, find rows the optimizer never touched or when a sparse row last got a gradient, check a loader, or build a seeded probe set? `workflows.md`.
- Interval on an effect over tokens of many documents or on a paired ablation, or on (or spikes in) a series over training steps? `statistics.md`, `scripts/bootstrap.py` (`cluster`, `paired`, `block`, `spikes`).
- Is the effect carried by a few documents, or is the selection circular? `statistics.md`.

## Core principles

- Causal over correlational: a unit that activates on X is a hypothesis until intervening on it changes the output on X.
- Every intervention gets a baseline: the same intervention on random units of the same layer, several draws.
- Prefer on-manifold interventions (scaling a write toward zero, patching from real tokens) over off-manifold ones.
- Resample at the level where samples cluster (documents, not tokens) and report how concentrated the effect is.
- Every count gets its total, every number its sample and interval type; tag claims measured, derived or hypothesized.
- Before a number is reported, a fresh checker recomputes it from the raw outputs.

## Editing this skill

- This file is a one-screen index: a plain question and its file pointer per line. Every feature gets one line; every doc and script appears on at least one. Details go in the doc or docstring; past one screen, cut or regroup first.
- Public and generic PyTorch: never name or specialize to a codebase, trainer, launcher, config or model class, or include a studied model's specifics (names, indices, steps, hosts, users, real numbers). Use placeholders and toy examples.
- Scripts: numpy ones declare dependencies inline; each keeps a CPU `--self-test` and, run from `scripts/`, passes `ruff check --line-length 120 --extend-select E501` and `ruff format --line-length 120 --check`.
- Docs are flat and tightly scoped: first a short plain-language opening a newcomer can read in seconds (what the technique is and when to use it, minimal jargon, any unavoidable term defined, the papers it rests on as arXiv or DOI hyperlinks), then the recipe, then pitfalls.
- When this skill is missing, wrong, ambiguous or stale, propose an edit (wording plus what exposed it) at a break or in your final report; edit after user approval. Edits must help any agent on any model; a cut or correction beats an addition.
