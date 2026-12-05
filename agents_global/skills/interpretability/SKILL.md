---
name: interpretability
description: Investigate what a trained model's units, channels, heads and representations do, with causal interventions and honest statistics, using generic PyTorch and numpy tooling. Use when measuring effective dimensionality, weight spectra or layer similarity (CKA); reading intermediate layers with a logit or Jacobian lens; characterizing attention heads (induction, copying), short convolution kernels or mixture-of-experts routing; capturing or intervening on activations with hooks (ablate, scale, patch, freeze); splitting an effect into direct and mediated routes or a channel into its writers; mining what text activates a unit; or putting intervals on an effect measured over tokens, documents or training steps. For performance measurement use the profiling skill; to write up findings use the report skill.
---

# Interpretability

Read only the file a line names; each script's module docstring documents it. Numpy scripts run standalone with `uv run --script scripts/<name>.py` (each declares its dependencies). Torch scripts (`hooks`, `lens`, `attention`, `outputs`, `routes`) are imported from the project's own interpreter with `scripts/` on `sys.path`. Every script checks itself with `--self-test`.

## Representations

- How many directions does an activation cloud use? `effective-dimensionality.md`, `scripts/effdim.py`.
- Did that change between checkpoints, or is it limited by sample size? `scripts/effdim.py --compare`, `--curve`.
- Is a weight matrix low rank, or a cloud dominated by an offset or massive channels? `geometry.md`, `scripts/spectra.py`.
- Which layers represent the same tokens alike? `cka.md`, `scripts/cka.py`.
- What does an intermediate layer already predict? `lenses.md`, `scripts/lens.py`.

## Components

- What does each attention head attend to, and which heads copy? `attention-heads.md`, `scripts/attention.py`.
- What does each channel of a short causal convolution do? `conv-kernels.md`, `scripts/conv_kernels.py`.
- How does a mixture-of-experts layer route tokens? `moe-routing.md`, `scripts/moe_routing.py`.
- Which components wrote a residual channel, or drive an MLP neuron? `decomposition.md`, `scripts/decompose.py`.

## Interventions and attribution

- Capture, ablate, scale, patch or freeze an activation? `hooks.md`, `scripts/hooks.py`.
- A hook does nothing, or results differ from the production path? `hooks.md` (fused kernels, sharded tensors).
- Sweep many units cheaply on a late sublayer? `hooks.md` (recomputing only the tail).
- Which ablation (zero, mean, median, resample), against what baseline, scored how? `ablations.md`.
- How much of an effect is direct, and how much goes through a norm or other factors? `routes.md`, `scripts/routes.py`.
- What did an intervention do to the predictions (loss, entropy, top-1, KL, temperature)? `outputs.md`, `scripts/outputs.py`.

## Triggers

- What text activates a unit, with evidence that does not restate the selection? `triggers.md`, `scripts/triggers.py`.

## Statistics

- Interval on an effect over tokens from many documents, or on a paired ablation? `statistics.md`, `scripts/bootstrap.py`.
- Interval on, or spikes in, a series over training steps? `statistics.md`, `scripts/bootstrap.py block|spikes`.
- Is the effect carried by a few documents, or is the selection circular? `statistics.md`.

## Workflows

- Read a few tensors from a checkpoint, check a loader, or build a seeded probe set? `workflows.md`.

## Core principles

- Causal over correlational: a unit that activates on X is a hypothesis until intervening on it changes the output on X.
- Every intervention gets a baseline: the same intervention on random units of the same layer, several draws.
- Prefer on-manifold interventions (scaling a write toward zero, patching from real tokens) over off-manifold ones.
- Resample at the level where samples cluster (documents, not tokens) and report how concentrated the effect is.
- Give every count its total, label every number's sample and interval type, and tag each claim as measured, derived or hypothesized.
- Before a number is reported, a fresh checker recomputes it from the raw outputs.

## Editing this skill

- Design goal: this file stays a concise, human-readable index that fits on one screen and lists every feature succinctly, one plain question plus its file pointer per line, under a few plain headings. Every new doc or script gets exactly one line here; details go in the doc or the script's docstring. If this file grows past one screen, cut or regroup before adding.
- Generic PyTorch only. The skill is public: never name or specialize to a codebase, trainer, launcher, config system or model class, and never include specifics of a model under investigation (model or run names, layer, unit, channel or head indices, checkpoint steps, hosts, users, organizations, numbers from a real study). Scripts take plain `torch.nn.Module`s, tensors and numpy arrays; use placeholders (`layer L`, `unit u`, `channel c`) and toy examples.
- Scripts: numpy-only scripts declare their dependencies inline for `uv run --script`; torch scripts are importable modules; every script runs a CPU self-test with `--self-test` and passes `ruff` at line length 120.
- Docs are flat, tightly scoped files that open with when to use them, then the recipe, then pitfalls.
- When using this skill exposes a workflow that is missing, wrong, ambiguous or stale, propose a concrete edit (the wording, and what exposed the gap) at a natural break or in your final report; edit only after the user approves. An edit must help any agent investigating any model; one session's workaround doesn't qualify; a cut or correction beats an addition; never include model specifics.
