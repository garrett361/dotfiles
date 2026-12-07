# Mining what activates a unit

Use this when you have a unit's per-token activations and want to say what text it responds to. The trap is circular evidence: tokens chosen because the unit is high always look like they excite it, so every test here defines its tokens from the text itself (a pattern, a repeat, a changed context) and then reads the unit. Background: [Bolukbasi et al. 2021, arXiv:2104.07143](https://arxiv.org/abs/2104.07143) show how a unit's top-activating text can suggest a simple concept the unit does not encode.

## Recipe

1. Collect, on one fixed token set: the unit's activation, the token ids, each token decoded on its own, the document ids, and the per-token NLL and entropy.
2. Screen for heavy-tailed units with `tail_screen` (or `triggers.py screen`) using both an absolute threshold and a threshold relative to each unit's median `|a|`. An absolute floor misses units with a smaller scale. Pass the document ids (`--docs`) and rank candidates among units whose events spread over many documents (for example no document holding more than a quarter of them); report one-document tails separately, since one long repetitive document can fill several units' tails.
3. Turn the hypothesis into text-defined spans: a regex on the decoded text (`regex_spans`), such as identifiers, hex strings or a delimiter pattern. Never define spans as "where the unit is high": onset profiles of such spans rise by construction.
4. Plot onset and offset profiles (`aligned_profile` at the span's start and end, `profile_summary`): does the activation jump at the span's first token and drop after its last?
5. Compare first occurrences with repeats of the same string later in the document (`first_vs_repeat`). A unit that fires on the first occurrence and not the repeat tracks unpredictable content, not the surface form.
6. Count counterexamples: high-NLL and high-entropy tokens where the unit is quiet (`counterexamples`). Many quiet hard tokens rule out "fires on hard tokens".
7. Run the context tests from `context_variants` and read the unit at the final position: full prefix vs only the last `K` tokens tests whether long context is needed; a shuffled prefix keeps the token statistics but removes order; an unrelated ordered prefix of equal length keeps length and natural text but removes relevance.
8. Pick examples by a stated percentile rule (`percentile_examples`, for example the 10th, 50th and 90th percentile of the span's peak), not only the top ones, and state the rule beside them.
9. Label categories at two granularities. Relabel a random sample independently (a second labeler or a blind second pass) and compute `label_agreement` at the fine and the coarse level; headline the granularity whose agreement is high.
10. Compare units by `topk_overlap` with `K` set by a reference unit's event count, not by thresholds at multiples of each unit's median, which give sets of incomparable size for units of different scale.

## Pitfalls

- Check whether the trigger position is trained: a separator or special token's own prediction may be masked from the loss, and if it nearly always ends its document no later scored token reads it, so it can carry very large activations with little or no function. Confirm with the token's embedding row when input embeddings are untied (unchanged across checkpoints under an optimizer without weight decay means no gradient at all); with an output head tied to the embedding, the row also gets gradient from the head. Report triggers at unscored positions separately, keep them out of activation-scale statistics (maxima, clamp or saturation shares), and test function only through scored positions.
- Circular spans: any span, onset or category defined by the unit's own activation cannot test a hypothesis about that unit.
- Event caps make counts lower bounds. Report how many rows hit the cap (`over_cap`), and run the relative screen too.
- Shuffled and absent context differ: shuffled text is itself unusual and can trigger a unit that tracks unpredictability, so compare against the unrelated ordered prefix before concluding anything about context.
- Decoding tokens one at a time splits multi-byte characters in byte-level tokenizers, so pieces can hold replacement characters and not join to the document text; check on a sample that the joined pieces equal the decoded document before trusting regex offsets.
- Give every share its count and total, put a Wilson interval on prevalences and resample documents for category shares (`statistics.md`).
- Save activations as float32 (`statistics.md`).
