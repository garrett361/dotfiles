# Prefill/Decode Disaggregation (PD): When, Where, and Why

Prefill/decode disaggregation (PD) splits LLM serving into dedicated prefill (P) and decode (D) worker pools connected by KV-state transfer. PD is primarily a latency-isolation and parallelism-decoupling mechanism that maximizes SLO-constrained goodput, and on large sparse MoE deployments it also raises raw throughput by letting each phase use its own expert-parallel layout, communication mode, and memory budget.

Every number here comes from the cited source, measured on its hardware and workload. Treat each as a hypothesis until it is measured on yours (profiling skill).

## 1. The Interference Problem

Colocating prefill and decode on the same GPUs degrades decode tail latency because the two phases sit on opposite sides of the hardware roofline, and chunked prefill bounds but does not eliminate that tax.

Let `B_d` be the decode batch size, `B_p` the prefill tokens in a step, `W` the active model weight bytes, `b` the weight width in bytes, `BW_hbm` HBM bandwidth, and `FLOP_peak` peak tensor-core throughput. A decode step has arithmetic intensity `I_d ~ 2 B_d / b` FLOPs/byte (forced by reading `W` once per step for `B_d` tokens; `I_d ~ B_d` in BF16) and stays HBM bandwidth-bound until `B_d` nears the ridge point (~200 tokens theoretical, ~500-600 measured at high TP; [Sarathi-Serve](https://arxiv.org/abs/2403.02310), Sec. 3.1, Fig. 6). Prefill saturates compute around ~512 tokens (Sec. 3.1, Fig. 4).

Scheduling a full prefill inside a decode step shifts step time from `t_dec ~ (W + KV_read) / BW_hbm` to `t_mix ~ t_dec + (2 (W / b) B_p + FLOP_attn) / FLOP_peak`. On A100s, naive hybrid batching inflates time-between-tokens (TBT) by up to 28.3x over a decode-only step ([Sarathi-Serve](https://arxiv.org/abs/2403.02310), Sec. 4.2, Fig. 9).

```
Colocated (full prefill):  [D][D][==== PREFILL ====][D][D]   <- TBT spike (up to 28.3x)
Chunked prefill (budget):  [D+P1][D+P2][D+P3][D+P4][D][D]    <- bounded TBT, slower TTFT, O(N^2) KV reads
Disaggregated (PD):     P: [==== PREFILL ====] --KV-->
                        D: [D][D][D][D][D][D][D][D][D]       <- zero prefill interference
```

Chunked prefill with stall-free batching ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)) caps tokens per step so decodes piggyback on prefill compute, cutting tail TBT sharply (e.g., P99 TBT from 0.68 s to 0.14 s on Yi-34B at token budget 1024, Table 4). Three structural costs remain:
- **KV read amplification**: splitting a prompt of length `S` into `N` chunks reloads prior chunks' KV from HBM `O(N^2)` times instead of `O(N)` (up to ~25% prefill overhead at chunk size 512, negligible at 2048; [Sarathi-Serve](https://arxiv.org/abs/2403.02310), Sec. 5.4.1).
- **TTFT vs. TBT coupling**: tightening the token budget lowers TBT but stretches TTFT (P50 TTFT rises from 0.53 s to 0.76-1.04 s in Table 4), and tile quantization penalizes non-aligned budgets (Sec. 4.3).
- **Residual jitter and parallelism lock-in**: co-running prefill still adds nonzero step latency, and both phases remain forced onto the same TP/PP layout.

## 2. Goodput Framing and Parallelism Decoupling

Under latency SLOs, PD wins on **goodput** (maximum request rate per GPU meeting both TTFT and TPOT/ITL targets) because it lets each phase choose its own parallelism, batch size, and hardware.

Under colocation, increasing TP to hit a tight TTFT target wastes all-reduce bandwidth during small-batch decode, while increasing PP or replication to scale decode stretches TTFT. Separating P and D breaks this coupling:
- **Prefill pool**: chooses TP to cut single-prompt execution time at low arrival rates, or PP/replication to cut queueing delay at high rates, batching prompts up to compute saturation ([DistServe](https://arxiv.org/abs/2401.09670), Sec. 3.1).
- **Decode pool**: chooses larger batch sizes (limited by KV memory and TPOT SLO) and parallelism suited to decode (TP when TPOT is tight, PP or replication for throughput; [DistServe](https://arxiv.org/abs/2401.09670), Sec. 3.2).
- **Heterogeneous or power-capped hardware**: because decode is memory-bound, it tolerates weaker compute ([Splitwise](https://arxiv.org/abs/2311.18677), Sec. III-G) or 50% GPU power caps (Sec. III-F, IV-D) with minimal TBT loss, whereas prefill scales with FLOPs.

Measured goodput gains are largest under tight SLOs: [DistServe](https://arxiv.org/abs/2401.09670) reports 2.0x-4.6x higher request rate than vLLM on OPT-13B/66B/175B and up to 7.4x vs. DeepSpeed-MII on OPT-13B/66B at 90% SLO attainment (Sec. 6.2, Figs. 8-9); [Splitwise](https://arxiv.org/abs/2311.18677) reports up to 1.4x throughput at 20% lower cost or 2.35x at iso-cost/iso-power (Abstract, Sec. IX); [TetriInfer](https://arxiv.org/abs/2401.11181) reports 38% fewer resources with 97% lower average TTFT and 47% lower average JCT on its light-prefill/heavy-decode workload (Abstract, Sec. 5.1); [Mooncake](https://www.usenix.org/system/files/fast25-qin.pdf) (FAST '25, Sec. 5.2.2, Fig. 1) reports 59%-498% higher effective capacity than vLLM across TBT thresholds (the [arXiv v5](https://arxiv.org/abs/2407.00079) version reports up to 525% on simulated long-context traces).

## 3. PD for Throughput

Even without latency targets (such as offline RL rollouts), PD raises raw tokens/s/GPU on large sparse MoE deployments by unlocking phase-specific expert parallelism, larger decode batches, dedicated KV memory, and CUDA-graphed decode steps.

In [DeepSeek's V3/R1 inference system](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md), prefill runs DP32/EP32 (4 nodes, 9 routed + 1 shared expert/GPU) while decode runs DP144/EP144 (18 nodes, 2 routed + 1 shared expert/GPU), delivering ~73.7k input tok/s/node (including cache hits) and ~14.8k output tok/s/node on H800s. [SGLang on 96 H100s](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/) replicates this with EP32 prefill (52.3k input tok/s/node at 2k input) and EP72 decode (22.3k output tok/s/node at 2k input, 5.2x over TP16). Four mechanisms drive these throughput gains:
- **Decode memory devoted to session state (forced)**: dropping prefill activation/scratch buffers and sharding MoE weights across high EP degrees frees HBM for KV cache, enabling ~4x larger decode batches (SGLang blog).
- **Phase-specific MoE EP layouts and communication modes (forced)**: prefill needs high-throughput normal all-to-all dispatch (dynamic symbolic shapes, e.g., DeepEP normal mode), whereas decode needs low-latency fixed-buffer dispatch (DeepEP low-latency mode); unified scheduling cannot run both modes inside one DP-attention communication group (SGLang blog).
- **Fixed-shape decode steps for CUDA graphs (forced)**: isolating decode lets engines capture masked-layout grouped GEMMs and low-latency dispatch into CUDA graphs, whereas prefill runs dynamic contiguous-layout GEMMs without graphs (SGLang blog).
- **Removal of prefill interference that caps decode batch size (assumed under mixed load)**: eliminating prefill interruption and DP-attention imbalance keeps decode batches full enough to sustain two-batch overlap (+25.5% decode throughput at 256 tokens/device in SGLang).

## 4. The Cost: State Transfer vs. Link Bandwidth

PD pays a mandatory network tax to move KV (and, for hybrid models, recurrent state) from P to D; transfer hides behind compute on fast RDMA/NVLink for long contexts, but bottlenecks on slow links or large MHA caches.

Using Einstein-style bracket notation with layer index `l`, sequence length `S`, element width `b` (bytes), KV heads `H_kv[l]`, head dimension `D_h`, MLA latent/RoPE dims `d_c, d_R`, and linear-attention recurrent heads/dims `H_r[l], D_k, D_v` (all byte formulas below are forced by architecture and dtype):
- **(a) GQA (e.g., Llama-3-70B, BF16)**: `bytes_kv[l] = 2 H_kv[l] D_h b S`. With `L = 80`, `H_kv = 8`, `D_h = 128`, `b = 2`: `320 KiB/tok` (`sum_l bytes_kv[l] / S`). At `S = 32,768`, one session moves `10.74 GB` (`10.0 GiB`).
- **(b) MLA latents (e.g., DeepSeek-V3, BF16)**: `bytes_mla[l] = (d_c + d_R) b S`. With `L = 61`, `d_c = 512`, `d_R = 64`, `b = 2`: `68.6 KiB/tok` (~4.7x smaller than Llama-3-70B GQA; ~34.3 KiB/tok in FP8). At `S = 32,768`, one session moves `2.30 GB`.
- **(c) Linear-attention / SSM recurrent state (fixed per session, independent of `S`)**: `bytes_rec[l] = H_r[l] D_k D_v b_state` (plus a small conv buffer). For a 60-layer hybrid with `45` linear layers, `H_r = 32`, `D_k = D_v = 128`, `b_state = 2` (BF16): `47.2 MB` fixed per session (`94.4 MB` in FP32) whether `S = 512` or `S = 128k`.

Hardware assumptions per GPU: `BW_ib = 45 GB/s` (~90% of 400 Gb/s NDR InfiniBand/RoCE line rate), `BW_nvl = 400 GB/s` (assumed effective intra-node NVLink, ~67% of A100's 600 GB/s peak), and `t_ctrl ~ 0.1-1 ms` RDMA setup. Transfer time is `t_xfer = bytes_total / BW_link + t_ctrl`:

| State type (`S = 32,768`) | Per token | Session bytes | 400 Gb/s IB/RoCE | Intra-node NVLink |
| --- | --- | --- | --- | --- |
| GQA (Llama-3-70B, BF16) | 320 KiB | 10.74 GB | ~239 ms | ~27 ms |
| MLA (DeepSeek-V3, BF16) | 68.6 KiB | 2.30 GB | ~51 ms | ~6 ms |
| Linear state (45L, BF16) | 0 (fixed) | 47.2 MB | ~1.1 ms | ~0.1 ms |

**When transfer hides behind compute**: with layer-wise streaming, layer `l` transfers while layer `l+1` computes, hiding whenever `bytes_layer[l] / BW_link <= t_prefill_layer[l]`. Because prefill attention FLOPs scale as `O(S^2)` while KV bytes scale as `O(S)`, longer prompts hide transfer better (under 7% of prompt compute on 200-400 Gb/s IB in [Splitwise](https://arxiv.org/abs/2311.18677), Sec. VI-A; under 0.1% of total latency over NVLink in [DistServe](https://arxiv.org/abs/2401.09670), Sec. 6.3). Transfer fails to hide when: (1) per-node cross-node bandwidth falls below ~100 Gb/s ([Mooncake](https://www.usenix.org/system/files/fast25-qin.pdf), FAST '25 Sec. 5.4.2, on 8x A800 nodes), (2) prompts are short (`S < 512`) so fixed control or recurrent-state overhead dominates, or (3) many P nodes fan into one D node and saturate its NICs.

## 5. When PD Is Not Worth It

Skip PD on dense models without latency SLOs, on small clusters, or when prompt lengths are too short to amortize transfer.

- **Throughput-only dense serving and small RL rollouts**: on dense models without TTFT/TPOT SLOs, colocated chunked prefill packs every step to the ridge point and uses 100% of GPUs for both phases ([DistServe](https://arxiv.org/abs/2401.09670), Sec. 7; [Splitwise](https://arxiv.org/abs/2311.18677), Sec. VI-E; [vLLM](https://docs.vllm.ai/en/latest/features/disagg_prefill/) explicitly notes disaggregated prefill does not improve raw throughput). For **RL rollouts** (where global tokens/s/GPU is the objective), PD pays off on large sparse MoE models or long-context rollouts via Section 3's mechanisms (high-EP decode batches, CUDA-graphed steps, dedicated KV HBM); on smaller dense models with short rollouts, stay colocated.
- **Short prompts and small clusters**: when `S` is a few hundred tokens, prefill fits inside a decode step with little TBT impact while PD adds RDMA and recurrent-state overhead; on a few GPUs down to a single GPU, splitting shrinks the parallelism space and leaves one side underutilized ([DistServe](https://arxiv.org/abs/2401.09670), Sec. 7).
- **Multi-turn agentic sessions**: each turn appends a short tool output to a long cached context. Naive PD that ships full KV back and forth on every turn wastes bandwidth, yet running appends locally on decode nodes often backfires in practice: local appends can consume a large share of decode busy time and raise per-token decode latency enough to cut decode throughput substantially, so routing every append (even short ones) through prefill and transferring only the delta pages the decode node lacks is frequently a clear win. Local appends still make sense only when appends are rare and tiny enough to fit in spare decode compute without shifting decode step time, or when cross-node bandwidth cannot absorb delta transfers.

## 6. Ratio and Elasticity

The optimal `P:D` node ratio is forced by the workload's prefill-to-decode compute-time ratio, and static splits lose capacity as traffic shifts.

Let `r_in` and `r_out` be the arrival rates of prefill and generated tokens, and `C_p`, `C_d` the per-node sustainable token rates of P and D. At steady state, `N_p / N_d ~ (r_in / C_p) / (r_out / C_d)`. Code completion (long prompts, short outputs) skews toward P (35P:5T in [Splitwise](https://arxiv.org/abs/2311.18677), Sec. VI-B), while conversation skews toward D (25P:15T in Splitwise; ~1:1 in [Mooncake](https://www.usenix.org/system/files/fast25-qin.pdf), FAST '25 Sec. 5.5).

Static splits suffer under drift: [Splitwise](https://arxiv.org/abs/2311.18677) measures a 7% throughput loss when a coding-provisioned heterogeneous cluster serves conversation traffic (Sec. VI-D), and [Mooncake](https://arxiv.org/abs/2407.00079) (arXiv v5, Sec. 8.1.1) shows an imbalanced 2P2D split losing TTFT to colocated vLLM. Three rebalancing strategies exist:
- **Elastic mixed pool**: keep buffer nodes that temporarily accept the opposite phase during spikes and return once queues drain ([Splitwise](https://arxiv.org/abs/2311.18677), Sec. IV-A).
- **Coarse role switching**: drain and repurpose whole nodes on minutes-scale drift (instant if both roles share parallelism; otherwise requires weight reload, as in [DistServe](https://arxiv.org/abs/2401.09670), Sec. 4.3).
- **Early rejection**: under overload, check D's predicted capacity at arrival before burning P compute, using lookahead to avoid anti-phase P/D oscillation ([Mooncake](https://arxiv.org/abs/2407.00079), arXiv v5 Sec. 7.2-7.4).

## 7. Design Variants

Production PD systems diverge along four axes: transfer initiator, transfer overlap, KV residency, and session affinity.

```
Pull (RDMA READ):   P [KV ready] <--- RDMA READ ---- D (reserves space, sets deadline)
Push (RDMA WRITE):  P [KV ready] ---- RDMA WRITE --> D (pre-allocates, advertises addr)
Shared KV Store:    P --put--> [Distributed DRAM/SSD Pool] <--get-- D (and P on next turn)
```

- **KV pull (`RDMA READ`) vs. push (`RDMA WRITE`)**: in pull (default in [vLLM](https://docs.vllm.ai/en/latest/features/disagg_prefill/) `NixlConnector` and [DistServe](https://arxiv.org/abs/2401.09670)), D allocates blocks and reads from P when ready, letting P buffer bursts and letting D enforce deadlines. In push (vLLM `NixlPushConnector`/`MooncakeConnector`, [Splitwise](https://arxiv.org/abs/2311.18677), and [SGLang](https://docs.sglang.io/docs/advanced_features/pd_disaggregation) bootstrap-indexed transfers), D pre-allocates and advertises destination addresses so P writes directly, saving a round trip at the cost of tighter coordination.
- **Layer-wise streaming vs. bulk transfer**: layer-wise streaming overlaps layer `l`'s transfer with layer `l+1`'s compute (Splitwise, Mooncake, [vLLM MooncakeConnector](https://docs.vllm.ai/en/latest/features/mooncake_connector_usage/) `layerwise`, and SGLang custom-memory-pool paths), cutting non-overlapped transfer to a few ms on long prompts; bulk transfer is simpler, avoids per-layer sync on short prompts (`S < 512`), and composes cleanly with preemption.
- **Shared distributed KV store ([Mooncake](https://arxiv.org/abs/2407.00079)-style)**: pools CPU DRAM/SSD across nodes with content-hashed prefix blocks, unifying P-to-D handoff and multi-turn prefix reuse over RDMA `get`/`put`.
- **Sessions pinned to decode nodes**: keeps KV and fixed linear-attention state warm in D's HBM/host tier so only new turns' delta pages cross between P and D, though returning sessions require skew-aware migration across DP ranks.

## 8. Decision Checklist

Use PD when most of the following hold; stay colocated with chunked prefill otherwise:
- **Objective**: you enforce strict TTFT/TPOT SLOs, OR you serve large sparse MoE / long-context RL rollouts where high-EP decode batches and CUDA-graphed steps raise net tokens/s/GPU.
- **Workload**: prompts are long (`S >= 2k` tokens) or highly variable, and concurrency saturates multiple replicas (`>= 16` GPUs).
- **Network**: you have `>= 100 Gb/s` per node (ideally `400 Gb/s` per GPU) RDMA or intra-node NVLink between P and D, keeping `bytes_session / BW_link` small relative to TTFT.
- **Parallelism**: P and D want different TP/PP/DP/EP layouts, communication modes, batch sizes, or hardware SKUs.
- **Operations**: your router supports P/D coordination, backpressure/early rejection, and P:D ratio tuning as input/output ratios drift.
