# Mixture-of-experts routing

A mixture-of-experts layer holds many parallel MLPs (experts) and a small router that sends each token to a few of them (its top k). Use this when you want to describe how a mixture-of-experts layer routes tokens (load balance, dead experts, specialization by data domain or token identity, experts that fire together) or to test what routing contributes by intervening on the router. Background: the sparsely gated layer ([Shazeer et al. 2017, arXiv:1701.06538](https://arxiv.org/abs/1701.06538)), load balancing ([Fedus et al. 2021, arXiv:2101.03961](https://arxiv.org/abs/2101.03961)) and a load-balancing bias used only for selection ([Wang et al. 2024, arXiv:2408.15664](https://arxiv.org/abs/2408.15664)).

## Recipe

1. Capture the router's output per layer: the top-k expert indices `[N, k]` and their weights, plus the token ids, document ids and one label per token (domain, language, token class) on a fixed evaluation set. Hook the router module itself; expert modules see tokens in routing order (`hooks.md`). A router usually returns a tuple (weights, indices, ...); `capture(router, fn=...)` passes it to `fn` as returned, so pick the indices and weights out there.
2. Run `uv run --script scripts/moe_routing.py idx.npy --n-experts E --scores w.npy --labels lab.npy --tokens tok.npy --docs doc.npy` per layer.
3. Load: effective experts by tokens and by weight (equal to `E` when balanced), dead experts, load CV and peak load. A gap between the two effective counts means some experts are picked often but with small weights.
4. Specialization: NMI between label and expert, and the Jensen-Shannon divergence between labels' expert distributions (0 when identical, `log 2` when disjoint). Split-half predictability says how much of the top-1 choice the token id alone explains; compare it to the majority-expert baseline.
5. Position: report the share of documents' first tokens sent to each layer's most common first-token expert beside that expert's share of other tokens (a per-token label NMI dilutes this to nothing), and test later positions by comparing early and late occurrences of the same token id inside the same long documents against a null that permutes the early/late label within each token id. Read the depth profile from token-id split-half predictability beside NMI with a coarse token class and with domain.
6. Co-activation: the PMI of expert pairs chosen for the same token, against the independent-routing value printed beside it (negative, because a token cannot pick an expert twice). Pairs far above that value fire together.

## Router interventions (workflow)

Wrap each in a context manager that restores the original state in `finally`, and verify the intervention fired.

- Keep top-k': in a forward hook on the router, keep each token's k' largest weights, zero the rest and rescale the kept ones to the original total weight, so only the number of experts changes. Sweep k' from k down to 1.
- Zero a selection bias: when routing adds a load-balancing bias to the scores only for selection, zero it temporarily and measure the change in loss and in the load statistics.
- Swap a component between checkpoints: replace one component's weights (router weights, bias, one expert) with another checkpoint's copy, run, restore. Control with a swap from the same checkpoint (a no-op) and, for router weights, a variant rescaled to the host's logit scale, since norms drift over training.
- Mean-replace or zero one expert's output (`hooks.md`), against random experts of the same layer.

## Pitfalls

- Dead experts depend on the sample size: report "no tokens out of N", and recount on a larger set before concluding an expert is dead.
- NMI grows with label granularity, and JS divergence with small groups; compare only at equal label sets and group sizes, and give each label's token count.
- Split the predictability test by documents (`--docs`), not rows, or repeated tokens in one document leak between halves.
- Selection and weighting can use different scores (a bias added only for selection); say which one the indices and weights came from.
- Routing statistics differ between training and evaluation when capacity limits drop tokens; record whether the captured path drops any.
