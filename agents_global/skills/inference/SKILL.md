---
name: inference
description: Understand, port and validate LLM inference engines, especially for RL rollouts. Use when adding a model to an inference engine; comparing engines for a workload; reasoning about prefill vs decode, KV or recurrent-state caches, batching and admission, CUDA-graph steps or prefill/decode disaggregation; checking that an engine's logprobs match a trainer's (batch invariance, bitwise trainer/inference parity, chunked vs recurrent linear attention); or wiring RL hooks (logprobs, routed experts, in-place weight updates). To measure speed, use the profiling skill; to write a kernel, the kernels skill.
---

# Inference

Paths in this skill are relative to this skill's directory. This skill covers how engines compute and how to change them without changing their answers. Measuring belongs to the profiling skill (`../profiling/SKILL.md`), writing kernels to the kernels skill (`../kernels/SKILL.md`). Keep everything here engine-agnostic: notes about one engine or project belong with that project, not in this skill.

## Rule: build the reference oracle before the first kernel

Before porting a model, make the reference implementation (usually the trainer's forward) dump what the port must reproduce: per-layer outputs, recurrent states, router choices and final logprobs, teacher-forced on real token sequences, with the exact config the checkpoint was trained under (recipe overrides, not constructor defaults). Bring the port up layer by layer against those dumps, and keep the comparison running as kernels change. The same oracle later becomes the parity harness (`parity.md`).

## Rule: compute the per-step floor before tuning

Decode is usually bandwidth-bound: one step reads the weights it touches (the active experts' share for a MoE) plus every live sequence's KV pages or recurrent state. Prefill is usually compute-bound. Write the step's ops into a `../profiling/scripts/roofline.py` ops file before tuning, so every measured step time has a floor to compare against, and state which precision the floor assumes.

## Pick the doc by the question

Read only what the matching line names.

- What does "zero trainer/inference mismatch" mean, and how can it hold when prefill and decode run different kernels? `parity.md`, "What parity means" and "Prefill vs decode".
- Why do chunked and recurrent linear attention (delta-rule, KDA, GDN) give different bits, and what are the options? `parity.md`, "Linear attention".
- Does an engine's batch-invariant or deterministic mode give parity with a trainer? `parity.md`, "Invariance is not parity".
- How to test parity, and what counts as passing? `parity.md`, "Harness".
- Parity is too costly: what are the cheaper fixes, and what do they leave unfixed? `parity.md`, "Alternatives".
- When and why to split prefill and decode onto separate workers (disaggregation), for latency targets or for throughput (large MoE expert parallelism, RL rollouts); what moving KV or recurrent state costs; multi-turn appends; P:D ratios? `disaggregation.md`.
- Measuring an engine (step time, throughput against concurrency, kernels inside captured CUDA graphs)? The profiling skill.
