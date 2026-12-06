# Hooks and interventions

A hook is a function PyTorch calls each time a module runs; it can record the module's input or output, or replace it. Use this when you need an activation from inside a model, or need to change one during a forward pass: ablate it (replace it with zero or a typical value), scale it, patch it (substitute its value from another input) or freeze it (hold it at its value from an unmodified pass).

## Recipe

1. Hook the module whose input or output is exactly the quantity you want, and check the call site passes it positionally.
2. Before indexing a captured tensor, write down which axis is sharded and how (sharded tensors, below).
3. Validate once against the production path. Either run the plain, unfused reference path on the same batch and compare per-token loss, or, when a fused kernel hides an intermediate and you recompute it from the weights, compare the recompute with what the kernel exposes (its returned intermediate, or the module output rebuilt from your recompute). Report the maximum and relative RMS difference; agreement within the tolerance of the precision the production kernels compute in (not only the stored weights' dtype: low-precision GEMMs with block scales put a full-precision recompute off by far more than the stored dtype's rounding) means conclusions transfer. Tell a wrong recompute from quantization noise by checking that the error is spread evenly over channels and tokens. When the hook needs a different execution path (unfused writes, eager instead of fused kernels), measure the per-token difference to the production path over the whole probe set (signed mean, mean absolute value, 99th percentile, spread of per-document means) and rerun the production path once to show it is deterministic: a loss delta measured on the hooked path is trustworthy only above that spread at the level it is reported.
4. Capture or intervene with the `hooks.py` context managers (or edit a weight, below), which remove their hooks on exit, including on an exception, and raise on a normal exit if their hook never fired.

## Forward hooks vs pre-hooks

- `module.register_forward_hook(fn)` calls `fn(module, args, output)` after the forward; returning a value replaces the output.
- `module.register_forward_pre_hook(fn)` calls `fn(module, args)` before the forward with the positional inputs; returning a tuple replaces them. Inputs passed by keyword are visible only with `with_kwargs=True`.

## Capturing a neuron inside an MLP

A gated MLP computes `h[s,f] = act(g[s,f]) * u[s,f]` with `g[s,f] = W_gate[f,d] x[s,d]` and `u[s,f] = W_up[f,d] x[s,d]`, then `y[s,d] = W_down[d,f] h[s,f]`. Neuron `f`'s activation `h[:, f]` exists only as the input to the down projection, so capture it with a pre-hook there: `capture(mlp.down, inputs=True)`.

The alternative is to capture `x` (the MLP's input) and recompute `g`, `u` and `h` from the weights, which also separates the gate and up parts. Validate the recompute once (Recipe step 3) before relying on it. Neuron `f`'s write into the residual stream is `h[s,f] W_down[d,f]` for that one `f`.

## Sharded and distributed tensors

- Data parallel and FSDP shard parameters, not activations: each rank sees full activations for its own slice of the batch.
- Tensor parallel splits the hidden axis: unit `f` lives on one rank, so map the global index to that rank and its local offset, or gather with `full_tensor()` on a DTensor (memory cost).
- Context parallel splits the sequence axis: map positions back to the document before joining.
- Save per rank with the rank in the file name and join offline.

## Sparse events above a threshold

To find where unit `u` fires strongly over many tokens without storing every activation, pass `capture` an `fn` that keeps `(row, position, unit, value)` for values above a threshold, with a cap of `K` events per row (keep the top `K`). Also record, per row, how many values crossed the threshold before capping, and whether the cap was hit. A hit cap makes every count a lower bound: report how many rows hit it. Store the threshold, the token total and the document total beside the events, so every count has its total.

## Ablating, scaling, patching and freezing

- Zero ablation sets the unit's input to the down projection to 0 (`ablate_units(down, idx)`). It is off-manifold when the unit is rarely near 0.
- Mean, median or constant ablation sets it to a per-unit value (`mode="mean"`, `"median"` or `"constant"`). `AblationSpec.parse("median").resolve(reference, idx, mask)` computes the value from a `capture` pass, optionally only over the loss mask. `ablations.md` covers which to choose.
- Position-restricted ablation edits only where a boolean mask over the input's leading axes is True (`positions=`), e.g. only the query positions under study, leaving every other position's activation untouched.
- Scaling multiplies it by `alpha` (`mode="scale"`). Sweep `alpha` from 1 toward 0 in steps for a dose-response curve; small steps stay on-manifold.
- Patching replaces it with its value on another real input (`replay` with a capture from that input), or with the value recorded at another token (`donor_patch(module, donor, positions)`, which writes the donor rows at the masked positions).
- Freezing records a quantity in a baseline pass and replays it in the intervention pass (`replay`), so it cannot respond to the intervention. Freezing a downstream unit while ablating an upstream one separates the direct effect from the effect mediated by the frozen unit.
- Baseline, scoring and collateral effects: `ablations.md`; fp32 logits and output metrics: `outputs.md`. Splitting an effect into routes (direct vs through a norm, Shapley, integrated gradients): `routes.md`.

## Editing weights

When a kernel reads a weight directly (no module call to hook), edit the weight instead of an activation: under `torch.no_grad()`, change it in place, run, and restore the saved values in `finally`. On sharded parameters change only the local shard, mapping global indices through the shard's offset in the sharding layout; the next gather picks up the edit. Two checks: rerun the unmodified model after the arms and require the base result bit for bit when the path was shown deterministic, else within its run-to-run spread (the restore worked), and edit one entry known to matter and require a nonzero effect (the edit reached the kernel).

## Recomputing only the tail

When the intervention is on one of the last sublayers, cache the input to the first changed module in a baseline pass and recompute only from there to the logits (for the final MLP: its input, the MLP, the final norm and the output head). This makes sweeps over many units cheap. Gate it on the same rows: the tail recompute with no intervention reproduces the full forward's logits and per-token loss within tolerance, and one real intervention agrees with a full forward. Redo the gate whenever the checkpoint, batch or configuration changes.

## Pitfalls

- Fused and custom kernels bypass hooks. Module hooks fire only when the module's `__call__` runs. A fused MLP kernel, a custom autograd function that takes `self.down.weight` directly, or a grouped expert GEMM never calls the submodule, so a hook on it never fires and an ablation silently does nothing. Under `torch.compile`, run the investigation in eager mode where you can, and otherwise verify every hook fired and changed the output. To see a value that passes only through a plain method, temporarily wrap that attribute on the instance, restore it in `finally`, and check that the wrapper ran.
- A float32 matmul in a reference recompute runs as TF32 (about 10 mantissa bits) when torch's float32 matmul precision is 'high' or 'medium' (`torch.get_float32_matmul_precision()`; the default is 'highest'). Set 'highest' for the recompute and restore the previous value afterwards, or state the precision used.
- Mixture-of-experts layers permute tokens before the experts: a hook on an expert sees its routed tokens in routing order, so map rows back to positions through the routing indices.
- A leaked hook silently changes every later measurement; when in doubt, check that `module._forward_hooks` and `module._forward_pre_hooks` are empty.
- `capture` detaches, so it cannot feed gradient work: for gradients with respect to an activation, record the undetached output in your own hook, and when parameters are frozen call `requires_grad_()` on the first recorded activation so the graph reaches later ones.
