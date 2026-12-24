# prime-rl

Covers trace capture, compile dumps, logprob A/Bs, proxy sizing, Slurm launches, startup timing and per-arm compile caches for prime-rl; read this before launching any profiling or timing run in that repo.

## Capturing traces in SFT

- `uv run sft @ <config> --trace-path ~/tmp/profiling/<investigation>/traces/<run> --max-steps 5` wraps the whole training loop in
  `torch.profiler` (CPU and CUDA, `record_shapes`) and writes `trace_<rank>.json.gz` per rank. A config
  validator requires `max_steps` and rejects `max_steps >= 10` when tracing.
- The trace includes compile-heavy step 1. Analyze the last step only. The loop wraps each micro-batch's forward
  in `record_function("forward")`, so a step has K CPU-side `forward` annotations (`cat == "user_annotation"`,
  each also projected onto the GPU stream), where K = `data.batch_size * model.cp / (world size *
  data.micro_batch_size)`. `scripts/trim_last_step.py` and `scripts/top_kernels.py`'s default window start at the last
  one, which is the last step only when K = 1; otherwise `scripts/top_kernels.py --annotation-index -K --annotation-span K`
  covers the last whole step (with K = 2, a 720 ms window for a logged `time/step` of 0.72 s).
- Per layer type and pass: `scripts/layer_inventory.py --annotation-index -K` (K as above; the window ends at `Optimizer.step#...`), `--layer-type` regexes on FSDP2 module names (`model\.layers\.0$`, `embed_tokens`, `lm_head`), and FSDP2's own copies as a class the totals skip: `--class 'fsdp/weights:(^| > )(fsdp::|FSDP::|RegisterPostBackward|aten::_foreach_copy_)' --total-skip nccl,fsdp/weights` (a custom grad-clamp module: `--class 'grad clamp:(^| > )<ClampModule>'`). For its recompute split, run `scripts/inductor_kernels.py --recompute-json` on the backward graphs, each labeled with its layer type. With the FP8 MoE path, the backward calls of DeepGEMM's `fp8_fp4_gemm_nt` and `m_grouped_fp8_fp4_gemm_nt_contiguous` land in the recompute row, since their op names do not match `--backward-op`; read their per-layer size from a non-checkpointed layer's recompute row.
- Compile dumps: `TORCH_LOGS=output_code,fusion,graph_breaks,recompiles TORCH_TRACE=<dir> TORCH_COMPILE_DEBUG=1 TORCH_COMPILE_DEBUG_DIR=<dir>` all reach the trainer (torch 2.13) and left steady-state step time unchanged on an 8-GPU run. `scripts/inductor_kernels.py` needs only `TORCH_COMPILE_DEBUG=1`: each rank writes a `torch_compile_debug/run_*-pid_<pid>` directory, and the pid in that rank's `TORCH_LOGS` lines in `trainer.log` (after the timestamp) names it. Graphs `model__<n>_{forward,backward}_*` follow compile order, e.g. one per distinct layer class.
- Per-step timing without the profiler: `<run dir>/monitors/file/metrics.jsonl`, merge records by `step`, take the median `time/step` (and `perf/peak_memory`, GiB) over steady-state steps; `scripts/run_metrics.py --summarize` does this per run. In RL run dirs the orchestrator (`producer` "orch") also logs `time/step` under the same step index with a different value (e.g. 249.8 s vs the trainer's 199.4 s), so pass `--prefer producer=trainer` to `scripts/run_metrics.py` and `--row-filter producer=trainer` to `scripts/compile_events.py`.
- Trainer logs of the ranks in `log.ranks_filter` (default `[0]`), lines prefixed `[trainer<rank>]:`, are in
  `<run dir>/logs/attempt_<N>/trainer.log`; every rank's own stdout/stderr is under `trainer/torchrun/` there. The
  launch environment reaches the trainer, so `TORCH_LOGS=recompiles uv run sft ...` works with
  `scripts/recompile_reasons.py <log> --rank 0 --step-regex 'Step (\d+) \|'`.
- One rank compiling mid-step stalls every other rank in the next collective, so attribute slow steps across all ranks:
  `scripts/compile_events.py <run dir>` reads every rank's `TORCH_LOGS=recompiles` lines and JIT cache listings
  (`<kind>_cache_<host>.txt` under `logs/attempt_N/`, written after training, e.g. `find $DG_JIT_CACHE_DIR/cache
  -mindepth 1 -maxdepth 1 -printf "%T@ %f\n"`; DeepGEMM's `DG_JIT_PRINT_COMPILER_COMMAND=1` lines carry no time).
  Write a Triton listing too (command in the script's docstring). Hand-written Triton kernels respecialize when an
  int argument such as a token count first becomes divisible by 16, which shows up only there.
- Throughput across arms that pad differently: `perf/throughput` and `perf/mfu` count pad tokens. Use real tokens from an arm without padding on the same samples: `scripts/run_metrics.py --summarize "tok_s_gpu=delta(progress/num_tokens)@<arm A> / time/step * <1/GPUs>"`.
- Without `[slurm]`, `uv run sft` runs single-node locally under torchrun, so it can run inside an `srun`/`sbatch`
  allocation. To inject code into the trainer processes without editing the repo (e.g. the sync-stack hooks), put
  a `sitecustomize.py` directory on `PYTHONPATH`; `analysis/cuda-syncs.md` has the tested recipe.
- Launching the trainer entrypoint directly (torchrun or a harness script, not `rl`/`sft`) needs
  `--no-monitors.prime`: the prime monitor is on by default and raises without the launcher.

## Logprob, step time and peak memory A/B

`scripts/prime_rl_logprob_ab.py` (usage in its docstring) answers "does my model change move per-token
logprobs, step time or peak memory?" without the full trainer: `dump` per arm, then `compare`, or `table` for
a PR. Its steps have no optimizer, so take full-step timing claims from SFT runs.

- Run both arms with the same world size and `--tokens-per-gpu`. The default `--text-glob` is relative to the
  working directory, so launch from the arm's worktree or pass an absolute glob.
- Dump the reference arm twice: the rerun is the noise floor. On one H200 (Qwen3-0.6B, 2048 tokens) a rerun
  was bitwise identical (`0 differ`), so any differing token is a real effect there; `--no-compile` moved
  1960 of 2048 tokens (mean |d| 0.031) and `--optimization-dtype bfloat16` moved none while cutting peak
  allocated memory from 5.08 to 3.44 GiB.

## Proxy for profiling, full model for timing

- For DeepSeek V4 Flash, a one-node run with 6 layers (`model.debug.num_layers = 6`), cp 8, ep 8, the same
  sequence length, and batch 1 matches the per-GPU tokens of an 8-node full-model run. Re-check the before/after
  step-time ratio against full-model untraced runs before trusting its traces.
- Keep full-model untraced runs as the timing claim.
- Its first 6 layers are sliding, sliding, CSA, HCA, CSA, HCA (`compress_ratios` 0, 0, 4, 128, 4, 128 in
  the DeepSeek-V4-Flash-0731 `config.json`), so the proxy exercises all three attention layer types.
- DeepSeek V4 with EP 8 inside a node, on 2 or more nodes: about 98% of the FSDP NIC bytes per layer are expert weights (on 2 nodes, 805 MB of expert all-gather per rank per layer against about 17 MB of dense all-gather per NIC), because each expert shard group has one rank per node and so runs on a single rail.

## Launching on Slurm

- `uv run sft ... --dry-run` renders `<run dir>/launcher/sft.sbatch` and the resolved config
  (`<run dir>/configs/attempt_1/resolved/sft.json`). Check the resolved config, then `sbatch --parsable`
  the script, chaining arms with `--dependency=afterany:<job>` to run them serially.
- `slurm.project_dir` defaults to the launch directory, so the arm's code is whatever worktree you launch
  from. Launch each arm from its own worktree, with submodules at their recorded commits and a venv built by
  `uv sync --all-extras --all-packages`.
- Any `--slurm.*` flag sends a single-node config through Slurm; pass `--slurm.partition <p>`, since it
  defaults to `cluster` (the job name defaults to `prime-rl`). The script uses `output_dir` verbatim after
  `cd $PROJECT_DIR`, so pass an absolute `--output-dir` if you launch from elsewhere.
- Multi-node SFT inside an existing allocation: a `multi_node` deployment requires `[slurm]` and runs only as an sbatch script (as of prime-rl `401be2c46`). Instead render a single-node config with `uv run sft ... --no-monitors.prime --dry-run`, with `data.batch_size` sized for all nodes, then on every node (`srun --jobid=<job> --overlap -N<N> --ntasks-per-node=1`) run `torchrun --nnodes <N> --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint <first host>:<port> -m prime_rl.trainer.sft.train @ <run dir>/configs/attempt_<a>/resolved/sft.json`, exporting `PRL_ATTEMPT_CONFIG_DIR` (that `resolved/` directory) and `PRL_ATTEMPT_LOG_DIR` (`<run dir>/logs/attempt_<a>`) as the sbatch templates do.

## Startup timing without a capture

Trainers with a built-in per-rank startup breakdown record every relaunch themselves: when each rank writes
`<dir>/phases_rank<R>.jsonl` in `host_phases` format (launch spans from the Slurm job start, the startup phases,
first-step sub-phases and the calls the trainer instruments, until the end of step 1), `scripts/host_phases.py <that
dir>` gives per-rank min, median, max and merged-clock spans with no project edit or PYTHONPATH hook. Add
`scripts/host_phases/` targets only for what the trainer does not instrument.

- A trainer that disables automatic GC just before the training loop and freezes after the first optimizer step runs step 1 onward without automatic collections, while imports, model build and checkpoint load before it pay automatic gen2 collections (17 per rank, 4.6-5.4 s, on a 4-rank proxy); see `analysis/startup.md`.
- The first optimizer step is about 80% Dynamo tracing of the foreach AdamW update, one call per AdamW group (187 tensors on a 6-layer proxy, 1,160 on a full-size model). Its gradient inputs are `as_strided` views into FSDP's shared reduce-scatter buffers (nonzero offsets, aliased), so a warm-up on scratch tensors would have to reproduce those layouts before the first backward.
- The compile-cache bundle key includes the run directory and the node venv path, so every new run directory compiles cold once: time warm starts on a run directory that already filled its bundle. The venv cache key hashes the installed packages' `RECORD` files, so a reinstall by a different uv version changes it (a repack and re-extract) even with `uv.lock` unchanged.
- Inductor's FX and AOT caches miss on any change under `src/`, by design (`torch.compiler.config.cache_key_tag` is the source fingerprint), so a bitwise A/B of two source arms cannot share a compile cache as `analysis/ab-hygiene.md` suggests; run both arms with deterministic compile and backward settings instead.
- The checkpoint load template (`AppState.state_dict` in `trainer/ckpt.py`) splits packed DTensors (fused qkv, dense gate_up) along their FSDP-sharded dimension, which redistributes them (all-to-all or all-gather): 0.05 s on 4 ranks without HSDP, 0.4-1.0 s at HSDP 2x2, 3.6-4.5 s at HSDP 2x8 over 2 nodes. An uninitialized template only moves that cost into the join.
- To make a test run save step N and exit cleanly, set `PRIME_RL_ADMIN_TOKEN` yourself (the launcher otherwise keeps its own operator token) and POST `/v1/actions` with `{"type": "pause", "step": N}` and the token in the `X-Prime-Admin-Token` header. The control port collides between runs that share a node, so give each run its own.

## Fresh compile caches per arm

sbatch exports the submitting environment, so set per-run caches at submit time:
`TILELANG_CACHE_DIR=~/tmp/profiling/caches/<run>/tilelang`, `TRITON_CACHE_DIR=/tmp/$USER/<run>/triton`,
`TORCHINDUCTOR_CACHE_DIR=/tmp/$USER/<run>/inductor`. Keep them outside the run directory: single-node jobs
re-run the run-directory check, which rejects anything the launcher did not write. TileLang's default cache
(`~/.tilelang/cache`) is shared across nodes and runs.

## Gotchas

- Jobs run `uv sync` at start and can fail on transient GitHub errors fetching wheels; resubmit.
- Fake data with `length = "fixed"` is one full-length document per row, so document-boundary code paths
  only see one case; use real packed data when they matter.
- Fake data with `length = "variable"` changes shapes every step, so hand-written Triton kernels respecialize and DeepGEMM JIT-compiles as new shapes appear, giving multi-second stall steps (DeepSeek V4: mHC kernels, 3 stalls in the first 17 of 40 steps, none after). For timing use `data.pad_to_seq_len = true`, or report steady state after the last compile event (`scripts/compile_events.py`).
