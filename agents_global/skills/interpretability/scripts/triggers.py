# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Mine what activates a unit from per-token activations and decoded tokens, with controls against circular evidence.

Inputs are flat over tokens: `acts` (one value per token, or tokens x units for the screen), `pieces` (each token
decoded on its own) and `doc_ids` (one id per token, each document contiguous).

`regex_spans(pieces, doc_ids, pattern)` finds spans by a regex on each document's decoded text, never by the unit
itself, and maps them to token ranges; a span is a `repeat` when the same string (case-folded) already occurred earlier
in its document. `aligned_profile(acts, spans, doc_ids, offsets, anchor)` stacks the activation at token offsets from
each span's first ("start") or last ("end") token, dropping spans whose window leaves the document, and
`profile_summary` gives the median and the share above a threshold at each offset. `first_vs_repeat(acts, spans)`
gives each span's peak, split into first occurrences and repeats, plus (first, repeat) peak pairs of the same string.

`counterexamples(acts, nll, entropy, active, nll_min, entropy_min)` counts the tokens with high NLL or entropy and how
many of them have the unit active, returning the quiet ones: tokens a unit for "hard tokens" should fire on but does
not. `percentile_examples(scores, quantiles)` picks representative examples at stated percentiles of a score instead
of the top ones. `coarsen(labels, mapping)` and `label_agreement(a, b)` (agreement and Cohen's kappa between two
independent labelings of the same items) check label noise at fine and coarse granularity.

`topk_overlap(a, b, k)` is the Jaccard overlap of two units' top-k tokens, comparable across units of different scale.
`tail_screen(acts, absolute, relative, cap, rows)` counts, per unit, tokens with `|a|` above an absolute threshold and
above `relative` times the unit's median `|a|`, and flags units with more than `cap` events in one row (an event capture
with that per-row cap would undercount them); with `doc_ids` it also gives how many documents hold each unit's
relative-threshold events and the largest document's share, since one repetitive document can fill a unit's whole tail.
`context_variants(tokens, position, keep, unrelated, rng)` builds the context tests for one position: the full document
prefix, only the last `keep` tokens, the prefix shuffled, and an unrelated ordered prefix of equal length, each ending
at the same window.

The CLI's `spans` command prints span counts, onset and offset profiles and first vs repeat peaks for a regex;
`screen` prints the heavy-tail screen; `--self-test` checks every function on synthetic data with known answers.

Usage:
  uv run --script triggers.py spans ACTS.npy PIECES.json DOC_IDS.npy --regex PATTERN [--before 5] [--after 5]
      [--threshold T]
  uv run --script triggers.py screen ACTS.npy --absolute A --relative R [--rows ROWS.npy --cap K] [--top N]
  uv run --script triggers.py --self-test
"""

import argparse
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from bootstrap import json_parent, write_json


class Span(NamedTuple):
    doc: int
    start: int
    end: int
    text: str
    repeat: bool


class Profile(NamedTuple):
    offsets: np.ndarray
    values: np.ndarray
    kept: np.ndarray


class HardTokens(NamedTuple):
    tokens: int
    active: int
    quiet_indices: np.ndarray


class TailScreen(NamedTuple):
    count_absolute: np.ndarray
    count_relative: np.ndarray
    median_abs: np.ndarray
    max_abs: np.ndarray
    over_cap: np.ndarray
    documents: np.ndarray | None = None
    top_document_share: np.ndarray | None = None


def document_bounds(doc_ids: np.ndarray) -> list[tuple[int, int, int]]:
    """(doc id, first token, one past the last token) for each contiguous document."""
    doc_ids = np.asarray(doc_ids)
    starts = np.flatnonzero(np.r_[True, doc_ids[1:] != doc_ids[:-1]])
    stops = np.r_[starts[1:], len(doc_ids)]
    return [(int(doc_ids[s]), int(s), int(e)) for s, e in zip(starts, stops)]


def regex_spans(pieces: Sequence[str], doc_ids: np.ndarray, pattern: str | re.Pattern[str]) -> list[Span]:
    """Token spans of regex matches on each document's decoded text, marking repeats of an earlier string."""
    regex = re.compile(pattern) if isinstance(pattern, str) else pattern
    spans = []
    for doc, first, stop in document_bounds(doc_ids):
        doc_pieces = pieces[first:stop]
        char_starts = np.cumsum([0] + [len(p) for p in doc_pieces])
        seen: set[str] = set()
        for match in regex.finditer("".join(doc_pieces)):
            if match.end() == match.start():
                continue
            start = first + int(np.searchsorted(char_starts, match.start(), side="right") - 1)
            end = first + int(np.searchsorted(char_starts, match.end() - 1, side="right") - 1)
            key = match.group(0).casefold()
            spans.append(Span(doc, start, end, match.group(0), key in seen))
            seen.add(key)
    return spans


def aligned_profile(
    acts: np.ndarray, spans: Sequence[Span], doc_ids: np.ndarray, offsets: Sequence[int], anchor: str = "start"
) -> Profile:
    """Activations at token offsets from each span's start or end, for spans whose window stays in the document."""
    acts, doc_ids, offsets_arr = np.asarray(acts), np.asarray(doc_ids), np.asarray(offsets)
    rows, kept = [], []
    for i, span in enumerate(spans):
        positions = (span.start if anchor == "start" else span.end) + offsets_arr
        if positions.min() < 0 or positions.max() >= len(acts) or np.any(doc_ids[positions] != span.doc):
            continue
        rows.append(acts[positions])
        kept.append(i)
    values = np.array(rows) if rows else np.empty((0, len(offsets_arr)))
    return Profile(offsets_arr, values, np.array(kept, dtype=int))


def profile_summary(profile: Profile, threshold: float) -> dict[str, np.ndarray]:
    """Median and share at or above threshold of the activation at each offset."""
    return {"median": np.median(profile.values, axis=0), "share_above": (profile.values >= threshold).mean(axis=0)}


def first_vs_repeat(
    acts: np.ndarray, spans: Sequence[Span], reduce: Callable[[np.ndarray], float] = np.max
) -> dict[str, np.ndarray]:
    """Peak activation of first-occurrence and repeat spans, and (first, first repeat) peak pairs of one string."""
    acts = np.asarray(acts)
    peaks = np.array([reduce(acts[s.start : s.end + 1]) for s in spans])
    repeat = np.array([s.repeat for s in spans], dtype=bool)
    first_peak: dict[tuple[int, str], float] = {}
    pairs: dict[tuple[int, str], tuple[float, float]] = {}
    for span, peak in zip(spans, peaks):
        key = (span.doc, span.text.casefold())
        if not span.repeat:
            first_peak[key] = float(peak)
        elif key not in pairs:
            pairs[key] = (first_peak[key], float(peak))
    return {"first": peaks[~repeat], "repeat": peaks[repeat], "pairs": np.array(list(pairs.values())).reshape(-1, 2)}


def counterexamples(
    acts: np.ndarray, nll: np.ndarray, entropy: np.ndarray, active: float, nll_min: float, entropy_min: float
) -> dict[str, HardTokens]:
    """For high-NLL and high-entropy tokens: how many, how many with the unit active, and the quiet ones' indices."""
    active_mask = np.abs(np.asarray(acts)) >= active
    out: dict[str, HardTokens] = {}
    for name, values, floor in (("high_nll", nll, nll_min), ("high_entropy", entropy, entropy_min)):
        values = np.asarray(values, dtype=float)
        hard = np.isfinite(values) & (values >= floor)
        out[name] = HardTokens(int(hard.sum()), int((hard & active_mask).sum()), np.flatnonzero(hard & ~active_mask))
    return out


def percentile_examples(scores: np.ndarray, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> dict[float, int]:
    """Index of the item at each quantile of the ascending scores (rank int(q (n - 1)))."""
    order = np.argsort(np.asarray(scores), kind="stable")
    return {q: int(order[int(q * (len(order) - 1))]) for q in quantiles}


def coarsen(labels: Sequence[str], mapping: Mapping[str, str]) -> list[str]:
    """Map fine labels to coarse ones, raising on a fine label the mapping lacks."""
    missing = sorted(set(labels) - set(mapping))
    if missing:
        raise KeyError(f"no coarse label for {missing}")
    return [mapping[label] for label in labels]


def label_agreement(a: Sequence[str], b: Sequence[str]) -> tuple[float, float]:
    """Raw agreement and Cohen's kappa between two labelings of the same items."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} and {len(b)} labels")
    first, second = np.asarray(a), np.asarray(b)
    observed = float(np.mean(first == second))
    classes = np.union1d(first, second)
    chance = float(sum(np.mean(first == c) * np.mean(second == c) for c in classes))
    return observed, (observed - chance) / (1 - chance) if chance < 1 else 1.0


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Jaccard overlap of the indices of the k largest values of a and of b."""
    top_a = set(np.argsort(-np.asarray(a), kind="stable")[:k].tolist())
    top_b = set(np.argsort(-np.asarray(b), kind="stable")[:k].tolist())
    return len(top_a & top_b) / len(top_a | top_b)


def tail_screen(
    acts: np.ndarray,
    absolute: float,
    relative: float,
    cap: int | None = None,
    rows: np.ndarray | None = None,
    doc_ids: np.ndarray | None = None,
) -> TailScreen:
    """Per-unit counts above an absolute and a median-relative threshold on |acts| [T, F], a per-row cap flag, and
    with doc_ids how many documents hold relative-threshold events and the largest document's share of them."""
    magnitude = np.abs(np.asarray(acts, dtype=np.float64))
    median = np.median(magnitude, axis=0)
    above = magnitude >= absolute
    over_cap = np.zeros(magnitude.shape[1], dtype=bool)
    if cap is not None:
        if rows is None:
            raise ValueError("a cap needs row ids")
        _, row_index = np.unique(np.asarray(rows), return_inverse=True)
        per_row = np.zeros((row_index.max() + 1, magnitude.shape[1]), dtype=np.int64)
        np.add.at(per_row, row_index, above)
        over_cap = (per_row > cap).any(axis=0)
    relative_events = magnitude >= relative * median
    documents = top_share = None
    if doc_ids is not None:
        if len(doc_ids) != len(magnitude):
            raise ValueError(f"{len(doc_ids)} document ids for {len(magnitude)} tokens")
        _, doc_index = np.unique(np.asarray(doc_ids), return_inverse=True)
        per_doc = [np.bincount(doc_index[relative_events[:, f]]) for f in range(magnitude.shape[1])]
        documents = np.array([int((counts > 0).sum()) for counts in per_doc])
        top_share = np.array([counts.max() / counts.sum() if counts.sum() else 0.0 for counts in per_doc])
    return TailScreen(
        above.sum(axis=0), relative_events.sum(axis=0), median, magnitude.max(axis=0), over_cap, documents, top_share
    )


def context_variants(
    tokens: np.ndarray, position: int, keep: int, unrelated: np.ndarray, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Full, truncated, shuffled-prefix and unrelated-prefix inputs that all end with the same last-keep window."""
    tokens = np.asarray(tokens)
    window_start = position - keep + 1
    if window_start < 0:
        raise ValueError(f"position {position} has fewer than {keep} tokens of window")
    prefix, window = tokens[:window_start], tokens[window_start : position + 1]
    if len(unrelated) < len(prefix):
        raise ValueError(f"unrelated text has {len(unrelated)} tokens, the prefix {len(prefix)}")
    return {
        "full": tokens[: position + 1],
        "truncated": window,
        "shuffled_prefix": np.concatenate([rng.permutation(prefix), window]),
        "unrelated_prefix": np.concatenate([np.asarray(unrelated)[: len(prefix)], window]),
    }


def self_test() -> None:
    """Check spans, profiles, controls, labels, overlaps, the screen and context variants on synthetic data."""
    rng = np.random.default_rng(0)
    pieces = ["the", " id", " ab", "12", "cd", " and", " ab", "12cd", " end", "x", " ab12", "cd", "."]
    doc_ids = np.array([0] * 9 + [1] * 4)
    spans = regex_spans(pieces, doc_ids, r"ab12cd")
    assert [(s.doc, s.start, s.end, s.repeat) for s in spans] == [(0, 2, 4, False), (0, 6, 7, True), (1, 10, 11, False)]
    acts = np.zeros(len(pieces))
    acts[[2, 3, 4, 10, 11]] = 10.0
    acts[[6, 7]] = 1.0
    peaks = first_vs_repeat(acts, spans)
    assert peaks["first"].tolist() == [10.0, 10.0] and peaks["repeat"].tolist() == [1.0]
    assert peaks["pairs"].tolist() == [[10.0, 1.0]]
    profile = aligned_profile(acts, spans, doc_ids, range(-1, 2))
    assert profile.kept.tolist() == [0, 1, 2] and profile.values[0].tolist() == [0.0, 10.0, 10.0]
    assert aligned_profile(acts, spans, doc_ids, range(-1, 4)).kept.tolist() == [0]
    summary = profile_summary(profile, 5.0)
    assert summary["share_above"].tolist() == [0.0, 2 / 3, 2 / 3]
    print("regex_spans, aligned_profile, first_vs_repeat: spans across token boundaries, repeats, document edges")

    nll = np.array([9.0, 1, 9, 9, np.nan, 1, 1, 1, 1, 1, 1, 1, 1])
    entropy = np.ones(len(pieces))
    found = counterexamples(acts, nll, entropy, active=5.0, nll_min=8.0, entropy_min=5.0)
    assert found["high_nll"].tokens == 3 and found["high_nll"].active == 2
    assert found["high_nll"].quiet_indices.tolist() == [0] and found["high_entropy"].tokens == 0
    assert percentile_examples(np.array([5.0, 1, 3, 2, 4]), (0.0, 0.5, 1.0)) == {0.0: 1, 0.5: 2, 1.0: 0}
    print("counterexamples, percentile_examples: quiet hard tokens found, percentile picks by rank")

    fine_a = ["hash", "uuid", "hash", "code", "uuid", "code"]
    fine_b = ["uuid", "uuid", "hash", "code", "hash", "code"]
    mapping = {"hash": "random string", "uuid": "random string", "code": "code"}
    fine_agreement, fine_kappa = label_agreement(fine_a, fine_b)
    coarse_agreement, coarse_kappa = label_agreement(coarsen(fine_a, mapping), coarsen(fine_b, mapping))
    assert fine_agreement == 4 / 6 and coarse_agreement == 1.0 and coarse_kappa == 1.0 > fine_kappa
    print(f"label_agreement: fine kappa {fine_kappa:.2f}, coarse kappa {coarse_kappa:.2f}")

    base = rng.normal(0, 1, 1000)
    assert topk_overlap(base, 1e6 * base, 50) == 1.0 and topk_overlap(base, -base, 50) == 0.0
    tokens, units = 400, 5
    screen_acts = rng.normal(0, 1, (tokens, units))
    screen_acts[:20, 3] = 1e4
    screen_acts[:, 4] *= 1e5
    row_ids = np.repeat(np.arange(4), tokens // 4)
    screen = tail_screen(screen_acts, absolute=1e3, relative=100.0, cap=10, rows=row_ids)
    assert screen.count_absolute[3] == screen.count_relative[3] == 20
    assert screen.over_cap.tolist() == [False, False, False, True, True]
    assert screen.count_absolute[4] > 300 and screen.count_relative[4] < 20
    docs = np.repeat(np.arange(40), tokens // 40)
    by_doc = tail_screen(screen_acts, absolute=1e3, relative=100.0, doc_ids=docs)
    assert by_doc.documents[3] == 2 and by_doc.top_document_share[3] == 0.5 and by_doc.documents[0] == 0
    try:
        tail_screen(screen_acts, absolute=1e3, relative=100.0, doc_ids=docs[:-1])
    except ValueError as err:
        assert "document ids" in str(err)
    else:
        raise AssertionError("mismatched document ids did not raise")
    print("topk_overlap, tail_screen: scale-free overlap; absolute vs relative thresholds; cap flag")

    document = np.arange(100, 130)
    unrelated = np.arange(500, 540)
    variants = context_variants(document, position=20, keep=5, unrelated=unrelated, rng=rng)
    assert all(v[-5:].tolist() == list(range(116, 121)) for v in variants.values())
    assert len(variants["full"]) == len(variants["shuffled_prefix"]) == len(variants["unrelated_prefix"]) == 21
    assert sorted(variants["shuffled_prefix"][:16].tolist()) == list(range(100, 116))
    assert variants["unrelated_prefix"][:16].tolist() == list(range(500, 516)) and len(variants["truncated"]) == 5
    print("context_variants: equal-length prefixes ending at the same window")
    print("self-test passed")


def main() -> None:
    """Parse arguments and print the requested trigger analysis."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", help="also write the printed numbers to this JSON file")
    sub = parser.add_subparsers(dest="command")
    common = json_parent()
    spans_cmd = sub.add_parser("spans", parents=[common])
    spans_cmd.add_argument("acts", help=".npy file, one activation per token")
    spans_cmd.add_argument("pieces", help=".json list of decoded tokens, one string per token")
    spans_cmd.add_argument("doc_ids", help=".npy file, one document id per token")
    spans_cmd.add_argument("--regex", required=True, help="pattern defining the spans on the decoded text")
    spans_cmd.add_argument("--before", type=int, default=5)
    spans_cmd.add_argument("--after", type=int, default=5)
    spans_cmd.add_argument("--threshold", type=float, help="also print the share at or above this activation")
    screen_cmd = sub.add_parser("screen", parents=[common])
    screen_cmd.add_argument("acts", help=".npy file, tokens x units")
    screen_cmd.add_argument("--absolute", type=float, required=True, help="absolute |activation| threshold")
    screen_cmd.add_argument("--relative", type=float, required=True, help="multiple of each unit's median |activation|")
    screen_cmd.add_argument("--rows", help=".npy file of row ids per token, for --cap")
    screen_cmd.add_argument("--cap", type=int, help="flag units with more events than this in one row")
    screen_cmd.add_argument("--docs", help=".npy file of document ids per token, to flag one-document tails")
    screen_cmd.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.command is None:
        parser.error("give a command or --self-test")
    acts = np.load(args.acts)
    if not np.isfinite(acts).all():
        raise ValueError(f"{args.acts} holds non-finite values (dtype {acts.dtype}; fp16 overflows above 65504)")
    if args.command == "spans":
        doc_ids = np.load(args.doc_ids)
        with open(args.pieces) as f:
            pieces = json.load(f)
        spans = regex_spans(pieces, doc_ids, args.regex)
        n_repeat = sum(s.repeat for s in spans)
        print(f"{len(spans)} spans in {len({s.doc for s in spans})} documents ({n_repeat} repeats)")
        results: dict[str, Any] = {
            "spans": len(spans),
            "documents": len({s.doc for s in spans}),
            "repeats": n_repeat,
            "profiles": [],
        }
        for anchor, offsets in (("start", range(-args.before, args.after + 1)), ("end", range(-args.after, 3))):
            for repeat in (False, True):
                subset = [s for s in spans if s.repeat == repeat]
                profile = aligned_profile(acts, subset, doc_ids, offsets, anchor)
                if len(profile.kept) == 0:
                    continue
                kind = "repeat" if repeat else "first"
                median = np.median(profile.values, axis=0)
                medians = " ".join(f"{o:+d}:{m:.3g}" for o, m in zip(offsets, median))
                print(f"{anchor} profile, {kind}, {len(profile.kept)} spans, median by offset: {medians}")
                entry = {"anchor": anchor, "kind": kind, "spans": len(profile.kept), "offsets": list(offsets)}
                results["profiles"].append(entry | {"median": median})
                if args.threshold is not None:
                    shares = profile_summary(profile, args.threshold)["share_above"]
                    results["profiles"][-1] |= {"threshold": args.threshold, "share above": shares}
                    print(
                        f"  share >= {args.threshold:g}: "
                        + " ".join(f"{o:+d}:{s:.2f}" for o, s in zip(offsets, shares))
                    )
        peaks = first_vs_repeat(acts, spans)
        results["peaks"] = peaks
        for kind in ("first", "repeat"):
            if len(peaks[kind]):
                print(f"{kind} spans: median peak {np.median(peaks[kind]):.3g} over {len(peaks[kind])}")
        if len(peaks["pairs"]):
            first, repeat = np.median(peaks["pairs"], axis=0)
            print(f"{len(peaks['pairs'])} same-string pairs: median peak first {first:.3g}, repeat {repeat:.3g}")
        write_json(args.json, results)
    else:
        rows = None if args.rows is None else np.load(args.rows)
        docs = None if args.docs is None else np.load(args.docs)
        screen = tail_screen(acts, args.absolute, args.relative, args.cap, rows, docs)
        print(
            f"{acts.shape[0]} tokens, {acts.shape[1]} units; |a| >= {args.absolute:g} or >= {args.relative:g} x median"
        )
        for unit in np.argsort(-screen.count_relative, kind="stable")[: args.top]:
            flag = " over cap" if screen.over_cap[unit] else ""
            if screen.documents is not None:
                flag += f", {screen.documents[unit]} documents, top one {screen.top_document_share[unit]:.0%}"
            print(
                f"unit {unit}: {screen.count_absolute[unit]} absolute, {screen.count_relative[unit]} relative, "
                f"median |a| {screen.median_abs[unit]:.3g}, max |a| {screen.max_abs[unit]:.3g}{flag}"
            )
        thresholds = {"absolute": args.absolute, "relative": args.relative, "cap": args.cap}
        write_json(args.json, {"tokens": acts.shape[0], "units": acts.shape[1], **thresholds, "screen": screen})


if __name__ == "__main__":
    main()
