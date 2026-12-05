---
name: interpretability
description: Investigate what a trained model's units, channels and representations do, with causal interventions and honest statistics, using generic PyTorch and numpy tooling. Use when measuring a representation's effective dimensionality, capturing or intervening on activations with hooks (ablate, scale, patch, freeze), testing whether a neuron or channel matters to the output, or putting intervals on an effect measured over tokens, documents or training steps. For performance measurement use the profiling skill; to write up findings use the report skill.
---

# Interpretability

Read only what the matching line names. Scripts are documented by their module docstrings. Run the numpy scripts with `uv run --script` (each declares its dependencies); import `scripts/hooks.py` from any Python environment with torch.

## Representations

- How many directions does a site's activation use? `effective-dimensionality.md`, `scripts/effdim.py`.
- Did that change between checkpoints or layers on the same tokens? `scripts/effdim.py --compare`.
- Is the estimate limited by sample size? `scripts/effdim.py --curve`.
- Does one channel or direction dominate the variance? `effective-dimensionality.md` (pitfalls).

## Hooks and interventions

- Capture a module's output or input, or a neuron inside an MLP? `hooks.md`, `scripts/hooks.py` (`capture`).
- Capture sparse events above a threshold with a per-row cap? `hooks.md` (sparse events).
- Ablate, mean-replace or scale units, against a random-unit baseline? `hooks.md`, `scripts/hooks.py` (`ablate_units`).
- Patch in or freeze a recorded activation? `hooks.md`, `scripts/hooks.py` (`replay`).
- A hook does nothing, or results differ from the production path? `hooks.md` (fused kernels, sharded tensors).
- Sweep many units cheaply on a late sublayer? `hooks.md` (recomputing only the tail).

## Statistics

- Interval on an effect over tokens from many documents? `statistics.md`, `scripts/bootstrap.py cluster`.
- Interval on a quantity tracked over training steps? `statistics.md`, `scripts/bootstrap.py block`.
- Is the effect carried by a few documents? `statistics.md`, `scripts/bootstrap.py cluster --top-k`.
- Pooled vs document-equal means, seed sensitivity, circular selection, labeling numbers? `statistics.md`.

## Core principles

- Causal over correlational: a unit that activates on X is a hypothesis until intervening on it changes the output on X.
- Every intervention gets a baseline: the same intervention on random units of the same layer, several draws.
- Prefer on-manifold interventions (scaling a write toward zero, patching from real tokens) over off-manifold ones.
- Resample at the level where samples cluster (documents, not tokens) and report how concentrated the effect is.
- Give every count its total, and label every number's sample and interval type.
- Tag each claim as measured, derived or hypothesized.
- Before a number is reported, a fresh checker recomputes it from the raw outputs.

## Editing this skill

- Generic PyTorch only. The skill is public: never name or specialize to a codebase, trainer, launcher, config system or model class, and never include specifics of a model under investigation (model or run names, layer, unit, channel or head indices, checkpoint steps, hosts, users, organizations, numbers from a real study). Scripts take plain `torch.nn.Module`s, tensors and numpy arrays; use placeholders (`layer L`, `unit u`, `channel c`) and toy examples.
- Keep this file a concise, human-readable list of every feature, one line each. Every new doc or script gets exactly one index line here; details go in the doc or the script's docstring, never here. If this file grows past about one screen, cut or regroup before adding.
- Docs are flat, tightly scoped files that open with when to use them, then the recipe, then pitfalls.
- When using this skill exposes a workflow that is missing, wrong, ambiguous or stale, propose a concrete edit (the wording, and what exposed the gap) at a natural break or in your final report; edit only after the user approves. An edit must help any agent investigating any model; one session's workaround doesn't qualify; a cut or correction beats an addition; never include model specifics.
