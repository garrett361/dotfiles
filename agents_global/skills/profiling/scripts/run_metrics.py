# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""A/B figures from a per-run summary CSV and per-step metrics: grouped bars with a noise band, and step lines.

Bars: `--csv` has one row per run with columns `group`, `variant`, and one column per metric. Each `--bar
COLUMN:TITLE` draws one panel with a bar per variant, panels side by side per group. `--noise V1,V2,...` shades the
min-to-max band of those variants (same-code repeats) in every panel, so a bar outside the band is a real effect.
Missing values are skipped. `--whiskers` draws each bar's COLUMN_min to COLUMN_max range (as `--summarize` writes it).
`--marker [BAR@]COLUMN:LABEL` (repeatable) draws a marker at each variant's value of COLUMN (e.g. a model's lower and
upper bound beside the measured bar), one shape per marker column, named in the legend, on the panels of `--bar` column
BAR (every `--bar` panel without it). `--stack
COL1+COL2+...:TITLE` (repeatable) draws a panel per group of horizontal stacked bars, one segment per column in order,
with the total printed at the bar end (e.g. memory split into a baseline and its overheads).

Lines: each `--lines METRIC` draws, per group, that metric over steps for every run named in the CSV's `run_dir`
column, with `--steady LO HI` shaded. A run dir is read as prime-rl's `<run_dir>/monitors/file/metrics.jsonl`; a
path to a `.jsonl` file is read directly, so any repo can log one JSON object per line with a `step` key and
metric keys (records of the same step are merged, and the last record carrying a metric wins). A path to a `.json`
file is read as one record at step 0 (its own `step` key if it has one), with nested keys joined by `/`
(`{"forward_ms": {"median": 2.9}}` gives `forward_ms/median`), for benchmarks that write one result object per run. `--prefer KEY=VALUE`
makes a record with that key value win instead, for logs where two processes write the same metric at a step.

Step filter: `--step-mod M:R` keeps only steps whose number is R modulo M (e.g. the steps that record a metric
every M steps), `--not-step-mod M:R` drops them; both apply with `--steady` in summary and step-table modes, so the
two populations of a run with periodic heavier steps are summarized apart.

Summary: `--summarize COLUMN=METRIC` (repeatable) writes the per-run summary CSV that the bar mode reads: one row per
`--run GROUP:VARIANT=RUN_DIR` with the median (`--stat mean` for the mean) of METRIC over the `--steady` steps (all
steps without it) in COLUMN, plus COLUMN_min and COLUMN_max (`--iqr` adds COLUMN_p25, COLUMN_p75 and COLUMN_n, the
quartiles and the count of values). The mean suits all-step views, where one-time stalls count. It also prints the rows as a markdown table. Non-finite values (NaN, inf) are
dropped, and a metric with no values in a run is reported on stderr. `--run` can replace `--csv` in lines mode
too; bars need the summary CSV. `--pool` merges the `--run`s that share a GROUP:VARIANT into one row whose statistic
is taken over all their selected values, e.g. the per-arm median of a once-per-run value (a startup phase logged at
the first step) over repeated runs of the arm. METRIC may also be a per-step product and ratio of terms and constants, evaluated
left to right, such as 'NUM / DEN', 'NUM / DEN * SCALE' or 'A * B / C' (spaces around `/` and `*` required, since
metric names contain slashes), e.g. "s_per_mtok=time/forward_backward / progress/num_tokens * 1e6" to normalize a
time by a varying per-step workload, or "tokens=perf/throughput * time/forward_backward" to recover a count that a
rate was computed from. Such products may be added and subtracted with ` + ` and ` - `, e.g. "perf/throughput *
time/forward_backward - progress/input_tokens - progress/output_tokens". A step missing any term, or dividing by
zero, is skipped. In `--step-table`, the METRIC text itself names the column.
Each term of METRIC may be `delta(NAME)`, the per-step increase of a cumulative counter, and may end in `@RUN_DIR` to
read it from another run. E.g. when arm B pads rows that arm A does not, on the same samples, B's non-padding
tokens/s/GPU on 64 GPUs is "tok_s_gpu=delta(progress/num_tokens)@runs/a / time/step * 0.015625".

Step table: `--step-table METRIC` (repeatable) writes one CSV row per step to `--out`, with a column per metric and
run, and prints each metric as a markdown table, runs side by side, ending in each run's max absolute and relative
diff from the first `--run` and the first step where they differ. Use it for parity checks (do two arms track step by
step?) and to read off per-step stalls; `--steady`
limits the steps and `--digits` sets the printed precision. METRIC takes the same forms as in `--summarize`.
`--stall-above X` adds rows with each run's 20th percentile over the table's steps (its unstalled step time while
fewer than 80% of steps stall) and the steps more than X above it (count, share, range of the excess), for counting
stalls such as a node's power-brake episodes.

Fit: `--fit "COLUMN=Y ~ X"` (repeatable) fits Y = intercept + slope * X by least squares over each run's `--steady`
steps, writes one CSV row per run and fit to `--out`, and prints intercept and slope with standard errors, r^2,
residual std (n - 2 degrees of freedom) and step count.
Y and X take the METRIC forms above. Use it to split a per-step time into a fixed part and a part proportional to a
workload that varies from step to step, e.g. "fb=time/forward_backward ~ perf/throughput * time/forward_backward"
gives seconds per token (slope) and the per-step cost that does not scale with tokens (intercept: optimizer, clip).

Large logs: `--line-filter TEXT` (repeatable) parses only the `.jsonl` lines that contain any TEXT, streaming the
file, so a multi-GB log that several processes write (e.g. `--line-filter '"producer": "trainer"'`, plus
`--line-filter '"progress/input_tokens"'` to also keep one other process's step records) is read in one pass and in
little memory. Each file is read once per invocation and shared by every metric.

Usage:
  uv run --script run_metrics.py --out parity.csv --step-table optim/grad_norm --step-table time/step \\
    --run "moe:main=runs/main" --run "moe:fix=runs/fix"
  uv run --script run_metrics.py --csv summary.csv --out bars.png --noise fp32-cap2,fp32-cap2-r2,fp32-main \\
    --bar "tok_s_gpu:tokens/s/GPU (higher is better)" --bar "peak_gib:peak memory GiB (lower is better)"
  uv run --script run_metrics.py --csv arms.csv --out roof.png --whiskers --bar "tok_s:tokens/s/GPU" \
    --marker "bound_lo:model, no overlap" --marker "bound_hi:model, full overlap"
  uv run --script run_metrics.py --csv memory.csv --out mem.png --stack "base+comm+transient:GiB per GPU"
  uv run --script run_metrics.py --csv summary.csv --out steps.png --lines time/step --steady 5 20
  uv run --script run_metrics.py --out summary.csv --steady 5 20 --summarize "step_s=time/step" \\
    --summarize "peak_gib=perf/peak_memory" --run "qwen:A0=runs/a0/bench" --run "qwen:A1=runs/a1/bench"
  uv run --script run_metrics.py --out fit.csv --steady 5 50 --prefer producer=trainer \\
    --line-filter '"producer": "trainer"' --fit "fb=time/forward_backward ~ perf/throughput * time/forward_backward" \\
    --run "prod:v2=runs/v2"
"""

import argparse
import csv
import functools
import json
import math
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#d55e00", "#f0e442", "#999999", "#000000"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--run", action="append", default=[], help="GROUP:VARIANT=RUN_DIR, instead of --csv")
    parser.add_argument("--summarize", action="append", default=[],
                        help="COLUMN=METRIC, one flag per summary column; writes a summary CSV to --out")
    parser.add_argument("--out", required=True,
                        help="output: the CSV with --summarize, --step-table or --fit, else the figure")
    parser.add_argument("--bar", action="append", default=[], help="COLUMN:TITLE")
    parser.add_argument("--noise", default=None, help="comma-separated same-code variants for the noise band")
    parser.add_argument("--whiskers", action="store_true", help="draw COLUMN_min to COLUMN_max on every bar")
    parser.add_argument("--marker", action="append", default=[], help="[BAR@]COLUMN:LABEL, a marker per bar")
    parser.add_argument("--stack", action="append", default=[], help="COL1+COL2+...:TITLE, stacked bars")
    parser.add_argument("--lines", action="append", default=[], help="per-step metric name in metrics.jsonl")
    parser.add_argument("--steady", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    parser.add_argument("--stat", choices=("median", "mean"), default="median", help="summary statistic per run")
    parser.add_argument("--iqr", action="store_true", help="with --summarize, add each column's quartiles and count")
    parser.add_argument("--pool", action="store_true", help="with --summarize, one row per GROUP:VARIANT over all its runs")
    parser.add_argument("--step-mod", default=None, metavar="M:R", help="keep only steps with step %% M == R")
    parser.add_argument("--not-step-mod", default=None, metavar="M:R", help="drop steps with step %% M == R")
    parser.add_argument("--title", default="")
    parser.add_argument(
        "--step-table", action="append", default=[], help="METRIC, write per-step values side by side per run"
    )
    parser.add_argument("--digits", type=int, default=6, help="significant digits in the --step-table markdown")
    parser.add_argument("--stall-above", type=float, default=None, metavar="X",
                        help="with --step-table, count steps more than X above the run's 20th percentile over the table's steps")
    parser.add_argument("--prefer", default=None, metavar="KEY=VALUE",
                        help="when several records of a step carry a metric, take the one whose KEY equals VALUE")
    parser.add_argument("--fit", action="append", default=[], metavar="COLUMN=Y ~ X",
                        help="least-squares Y = intercept + slope * X per run over the --steady steps")
    parser.add_argument("--line-filter", action="append", default=[], metavar="TEXT",
                        help="parse only .jsonl lines containing any TEXT, streaming the file (repeatable)")
    args = parser.parse_args()
    args.prefer = tuple(args.prefer.split("=", 1)) if args.prefer else None
    args.step_mod = tuple(map(int, args.step_mod.split(":"))) if args.step_mod else None
    args.not_step_mod = tuple(map(int, args.not_step_mod.split(":"))) if args.not_step_mod else None
    global LINE_FILTERS
    LINE_FILTERS = tuple(args.line_filter)
    return args


LINE_FILTERS: tuple[str, ...] = ()


def step_selected(step, args):
    """Whether STEP lies in --steady and passes --step-mod and --not-step-mod."""
    if args.steady and not args.steady[0] <= step <= args.steady[1]:
        return False
    if args.step_mod and step % args.step_mod[0] != args.step_mod[1]:
        return False
    return not (args.not_step_mod and step % args.not_step_mod[0] == args.not_step_mod[1])


def read_rows(args):
    if args.csv:
        with open(args.csv) as f:
            return list(csv.DictReader(f))
    rows = []
    for spec in args.run:
        key, run_dir = spec.split("=", 1)
        group, variant = key.split(":", 1)
        rows.append({"group": group, "variant": variant, "run_dir": run_dir})
    return rows


def write_summary(rows, args):
    columns = [spec.split("=", 1) for spec in args.summarize]
    fields = ["group", "variant", "run_dir"]
    for column, _ in columns:
        fields += [column, f"{column}_min", f"{column}_max"]
        if args.iqr:
            fields += [f"{column}_p25", f"{column}_p75", f"{column}_n"]
    if args.pool:
        pooled = {}
        for row in rows:
            key = (row["group"], row["variant"])
            if key in pooled:
                pooled[key]["run_dir"] += ";" + row["run_dir"]
            else:
                pooled[key] = dict(row)
        rows = list(pooled.values())
    for row in rows:
        for column, metric in columns:
            values = [
                v
                for run_dir in row["run_dir"].split(";")
                for s, v in load_metric(run_dir, metric, args.prefer)
                if step_selected(s, args) and math.isfinite(v)
            ]
            if not values:
                print(f"warning: no finite '{metric}' values in {row['run_dir']} for the steps asked", file=sys.stderr)
            row[column] = getattr(statistics, args.stat)(values) if values else ""
            row[f"{column}_min"] = min(values) if values else ""
            row[f"{column}_max"] = max(values) if values else ""
            if args.iqr:
                quartiles = statistics.quantiles(values, n=4) if len(values) > 1 else values * 3
                row[f"{column}_p25"] = quartiles[0] if values else ""
                row[f"{column}_p75"] = quartiles[2] if values else ""
                row[f"{column}_n"] = len(values)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    spread = "p25-p75, min-max, n" if args.iqr else "min-max"
    print("| group | variant | " + " | ".join(f"{c} ({args.stat}, {spread})" for c, _ in columns) + " |")
    print("|---|---|" + "---|" * len(columns))
    for row in rows:
        cells = [
            (
                f"{row[c]:.4g} ({row[c + '_p25']:.4g}-{row[c + '_p75']:.4g}, {row[c + '_min']:.4g}-{row[c + '_max']:.4g}, "
                f"{row[c + '_n']})"
                if args.iqr
                else f"{row[c]:.4g} ({row[c + '_min']:.4g}-{row[c + '_max']:.4g})"
            )
            if row[c] != ""
            else ""
            for c, _ in columns
        ]
        print(f"| {row['group']} | {row['variant']} | " + " | ".join(cells) + " |")
    print(f"wrote {args.out}")


def number(value):
    return float(value) if value not in ("", None) else None


MARKERS = ["v", "^", "D", "o", "s", "P"]


def draw_stack(ax, rows, group, spec):
    """One group's stacked horizontal bars: a segment per column of SPEC (COL1+COL2+...:TITLE), totals at the ends."""
    columns, title = spec.split(":", 1)
    columns = columns.split("+")
    items = [r for r in rows if r["group"] == group and any(number(r.get(c)) is not None for c in columns)]
    if not items:
        ax.set_visible(False)
        return
    labels = [r["variant"] for r in items]
    left = [0.0] * len(items)
    for i, column in enumerate(columns):
        widths = [number(r.get(column)) or 0.0 for r in items]
        ax.barh(labels, widths, left=left, color=PALETTE[i % len(PALETTE)], label=column)
        left = [a + b for a, b in zip(left, widths)]
    high = max(left)
    for y, total in enumerate(left):
        ax.text(total + 0.01 * high, y, f"{total:,.3g}" if abs(total) < 100 else f"{total:,.0f}", va="center",
                fontsize=8)
    ax.set_xlim(0, high * 1.15 if high > 0 else 1)
    ax.invert_yaxis()
    ax.set_title(f"{group}: {title}", loc="left", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=len(columns), frameon=False)


def draw_bars(rows, args):
    groups = list(dict.fromkeys(row["group"] for row in rows))
    noise = set(args.noise.split(",")) if args.noise else set()
    panels = args.bar + args.stack
    fig, axes = plt.subplots(
        len(panels), len(groups), figsize=(6.5 * len(groups), 3.2 * len(panels)), squeeze=False
    )
    for row_index, spec in enumerate(args.stack, start=len(args.bar)):
        for col_index, group in enumerate(groups):
            draw_stack(axes[row_index][col_index], rows, group, spec)
    for row_index, spec in enumerate(args.bar):
        column, title = spec.split(":", 1)
        for col_index, group in enumerate(groups):
            ax = axes[row_index][col_index]
            items = [(r["variant"], number(r.get(column))) for r in rows if r["group"] == group]
            items = [(v, x) for v, x in items if x is not None]
            if not items:
                ax.set_visible(False)
                continue
            labels = [v for v, _ in items]
            values = [x for _, x in items]
            single = bool(args.marker or args.whiskers)
            colors = ["#999999" if v in noise else PALETTE[0 if single else i % len(PALETTE)]
                      for i, v in enumerate(labels)]
            ax.barh(labels, values, color=colors)
            group_rows = {r["variant"]: r for r in rows if r["group"] == group}
            if args.whiskers:
                spans = [(number(group_rows[v].get(f"{column}_min")), number(group_rows[v].get(f"{column}_max")))
                         for v in labels]
                for y, (x, (lo, hi)) in enumerate(zip(values, spans)):
                    if lo is not None and hi is not None:
                        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], color="#333333", capsize=3, linewidth=1)
            marked = []
            for m, marker_spec in enumerate(args.marker):
                marker_column, marker_label = marker_spec.split(":", 1)
                if "@" in marker_column:
                    bar_column, marker_column = marker_column.split("@", 1)
                    if bar_column != column:
                        continue
                points = [(y, number(group_rows[v].get(marker_column))) for y, v in enumerate(labels)]
                points = [(y, x) for y, x in points if x is not None]
                if points:
                    ax.scatter([x for _, x in points], [y for y, _ in points], marker=MARKERS[m % len(MARKERS)],
                               color="#000000", s=28, zorder=3, label=marker_label)
                    marked += [x for _, x in points]
            if marked:
                ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=4, frameon=False)
            band = [x for v, x in items if v in noise]
            if len(band) > 1:
                ax.axvspan(min(band), max(band), color="#cc0000", alpha=0.12, linewidth=0)
            low, high = min(values + marked), max(values + marked)
            if low > 0 and (high - low) < 0.2 * low:
                spread = high - low + 1e-9
                ax.set_xlim(low - 0.6 * spread - 0.01 * low, high + 0.35 * spread + 0.01 * low)
                ax.text(0.99, 0.02, "axis does not start at 0", transform=ax.transAxes, ha="right", fontsize=7,
                        color="#555555")
            else:
                ax.set_xlim(min(low, 0), high * 1.15 if high > 0 else 1)
            x_lo, x_hi = ax.get_xlim()
            for y, x in enumerate(values):
                text = f"{x:,.3g}" if abs(x) < 100 else f"{x:,.0f}"
                if single:
                    ax.text(x_lo + 0.01 * (x_hi - x_lo), y, text, va="center", fontsize=8, color="#ffffff")
                else:
                    ax.text(x + 0.01 * (x_hi - x_lo), y, text, va="center", fontsize=8)
            ax.invert_yaxis()
            ax.set_title(f"{group}: {title}", loc="left", fontsize=10)
            ax.grid(axis="x", alpha=0.3)
    if not any(ax.get_visible() for ax in axes.flat):
        sys.exit("no bar values: each --bar COLUMN must be a numeric column of --csv (written by --summarize)")
    if noise:
        fig.text(0.5, 0.005, f"Gray bars: same-code repeats ({', '.join(sorted(noise))}); red band: their min-to-max.",
                 ha="center", fontsize=9)
    return fig


def flatten(record, prefix=""):
    flat = {}
    for key, value in record.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}/"))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


@functools.lru_cache(maxsize=None)
def read_records(path, line_filters=()):
    """Records of a .json result or a .jsonl log; with line_filters, only the lines that contain any of them."""
    if path.suffix == ".json":
        return [{"step": 0, **flatten(json.loads(path.read_text()))}]
    with path.open(errors="replace") as f:
        return [json.loads(line) for line in f
                if line.strip() and (not line_filters or any(text in line for text in line_filters))]


def load_steps(run_dir, metric, prefer=None):
    """Per-step values of METRIC. The last record of a step wins, unless a record matches PREFER (KEY, VALUE)."""
    values = {}
    path = Path(run_dir)
    if not path.is_file():
        path = path / "monitors/file/metrics.jsonl"
    for record in read_records(path, LINE_FILTERS):
        step = record.get("step")
        if step is None or metric not in record:
            continue
        preferred = prefer is not None and str(record.get(prefer[0])) == prefer[1]
        if preferred or step not in values or not values[step][0]:
            values[step] = (preferred, record[metric])
    return sorted((step, value) for step, (_, value) in values.items())


def load_term(run_dir, term, prefer=None):
    """Per-step values of one term: NAME or delta(NAME), optionally suffixed @RUN_DIR to read another run."""
    if "@" in term:
        term, run_dir = term.rsplit("@", 1)
    if term.startswith("delta(") and term.endswith(")"):
        previous = 0.0
        deltas = []
        for step, value in load_steps(run_dir, term[len("delta(") : -1], prefer):
            deltas.append((step, value - previous))
            previous = value
        return deltas
    return load_steps(run_dir, term, prefer)


def load_operand(run_dir, text, prefer=None):
    """A constant (float) or a per-step dict of a term's values."""
    try:
        return float(text)
    except ValueError:
        return dict(load_term(run_dir, text, prefer))


def load_metric(run_dir, spec, prefer=None):
    """Per-step values of a sum or difference of products (see load_product), over the steps every product has."""
    parts = re.split(r" ([+-]) ", spec)
    if len(parts) == 1:
        return load_product(run_dir, spec, prefer)
    products = [dict(load_product(run_dir, part.strip(), prefer)) for part in parts[::2]]
    steps = set.intersection(*(set(product) for product in products))
    values = []
    for s in sorted(steps):
        value = products[0][s]
        for sign, product in zip(parts[1::2], products[1:]):
            value = value + product[s] if sign == "+" else value - product[s]
        values.append((s, value))
    return values


def load_product(run_dir, spec, prefer=None):
    """Per-step values of a term (see load_term), or of 'T1 op T2 op ...' with op in {*, /}, left to right."""
    parts = re.split(r" ([*/]) ", spec)
    if len(parts) == 1:
        return load_term(run_dir, spec, prefer)
    operands = [load_operand(run_dir, part.strip(), prefer) for part in parts[::2]]
    steps = set.intersection(*(set(op) for op in operands if isinstance(op, dict)))
    values = []
    for s in sorted(steps):
        value = operands[0] if isinstance(operands[0], float) else operands[0][s]
        for op, operand in zip(parts[1::2], operands[1:]):
            factor = operand if isinstance(operand, float) else operand[s]
            if op == "*":
                value *= factor
            elif factor:
                value /= factor
            else:
                value = None
                break
        if value is not None:
            values.append((s, value))
    return values


def write_fit(rows, args):
    """Least-squares Y = intercept + slope * X per run and fit over the --steady steps, as CSV and markdown."""
    out_rows = []
    for row in rows:
        for fit in args.fit:
            column, formula = fit.split("=", 1)
            y_spec, x_spec = (side.strip() for side in formula.split(" ~ ", 1))
            ys = dict(load_metric(row["run_dir"], y_spec, args.prefer))
            xs = dict(load_metric(row["run_dir"], x_spec, args.prefer))
            steps = [s for s in sorted(set(ys) & set(xs))
                     if (not args.steady or args.steady[0] <= s <= args.steady[1])
                     and math.isfinite(ys[s]) and math.isfinite(xs[s])]
            result = {"group": row["group"], "variant": row["variant"], "fit": column, "n": len(steps)}
            if len(steps) >= 3:
                x = [xs[s] for s in steps]
                y = [ys[s] for s in steps]
                line = statistics.linear_regression(x, y)
                residuals = [yi - line.intercept - line.slope * xi for xi, yi in zip(x, y)]
                r = statistics.correlation(x, y)
                resid_std = math.sqrt(sum(e * e for e in residuals) / (len(x) - 2))
                x_mean = statistics.fmean(x)
                sxx = sum((xi - x_mean) ** 2 for xi in x)
                result.update(intercept=line.intercept, slope=line.slope, r2=r * r, resid_std=resid_std,
                              intercept_se=resid_std * math.sqrt(1 / len(x) + x_mean**2 / sxx),
                              slope_se=resid_std / math.sqrt(sxx), x_min=min(x), x_max=max(x))
            else:
                print(f"warning: {column}: fewer than 3 steps with both terms in {row['run_dir']}", file=sys.stderr)
            out_rows.append(result)
    fields = ["group", "variant", "fit", "n", "intercept", "intercept_se", "slope", "slope_se", "r2", "resid_std",
              "x_min", "x_max"]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print("| group | variant | fit | n | intercept (+- se) | slope (+- se) | r^2 | resid std | x range |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|")
    for r in out_rows:
        if "slope" in r:
            print(f"| {r['group']} | {r['variant']} | {r['fit']} | {r['n']} "
                  f"| {r['intercept']:.4g} +- {r['intercept_se']:.2g} | {r['slope']:.4g} +- {r['slope_se']:.2g} "
                  f"| {r['r2']:.3f} | {r['resid_std']:.3g} | {r['x_min']:.4g}-{r['x_max']:.4g} |")
        else:
            print(f"| {r['group']} | {r['variant']} | {r['fit']} | {r['n']} | | | | | |")
    print(f"wrote {args.out}")


def draw_lines(rows, args):
    groups = list(dict.fromkeys(row["group"] for row in rows))
    fig, axes = plt.subplots(
        len(args.lines), len(groups), figsize=(6.5 * len(groups), 3.4 * len(args.lines)), squeeze=False
    )
    for row_index, metric in enumerate(args.lines):
        for col_index, group in enumerate(groups):
            ax = axes[row_index][col_index]
            for i, r in enumerate(r for r in rows if r["group"] == group and r.get("run_dir")):
                points = load_steps(r["run_dir"], metric, args.prefer)
                ax.plot([s for s, _ in points], [v for _, v in points], label=r["variant"], color=PALETTE[i % len(PALETTE)],
                        linewidth=1.2, marker=".", markersize=3)
            if args.steady:
                ax.axvspan(args.steady[0], args.steady[1], color="#999999", alpha=0.1, linewidth=0)
            ax.set_title(f"{group}: {metric} per step", loc="left", fontsize=10)
            ax.set_xlabel("step")
            ax.grid(alpha=0.3)
            values = [v for r in rows if r["group"] == group and r.get("run_dir")
                      for s, v in load_steps(r["run_dir"], metric, args.prefer)
                      if (not args.steady or s >= args.steady[0]) and math.isfinite(v)]
            if not values:
                print(f"warning: no finite '{metric}' values for group {group}", file=sys.stderr)
            else:
                pad = 0.1 * (max(values) - min(values) + 1e-9)
                ax.set_ylim(min(values) - pad, max(values) + pad)
            ax.legend(fontsize=7, ncol=2)
    return fig


def write_step_table(rows, args):
    """One CSV row per step with a column per (metric, run); prints each metric as markdown with the max |diff| vs
    the first run, so a parity check reads off which runs track step by step."""
    labels = [f"{r['group']}:{r['variant']}" for r in rows]
    by_metric = {
        metric: [dict(load_metric(r["run_dir"], metric, args.prefer)) for r in rows] for metric in args.step_table
    }
    steps = sorted({s for per_run in by_metric.values() for values in per_run for s in values})
    steps = [s for s in steps if step_selected(s, args)]
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step"] + [f"{metric}@{label}" for metric in args.step_table for label in labels])
        for s in steps:
            writer.writerow([s] + [per_run[i].get(s, "") for per_run in by_metric.values() for i in range(len(rows))])
    for metric, per_run in by_metric.items():
        print(f"\n{metric}\n")
        print("| step | " + " | ".join(labels) + " |")
        print("|---:|" + "---:|" * len(labels))
        for s in steps:
            cells = [f"{values[s]:.{args.digits}g}" if s in values else "" for values in per_run]
            print(f"| {s} | " + " | ".join(cells) + " |")
        diffs, rel_diffs, first_diffs = [], [], []
        for values in per_run:
            shared = [s for s in steps if s in values and s in per_run[0]]
            diffs.append(f"{max(abs(values[s] - per_run[0][s]) for s in shared):.3g}" if shared else "")
            rel = [abs(values[s] - per_run[0][s]) / abs(per_run[0][s]) for s in shared if per_run[0][s] != 0]
            rel_diffs.append(f"{max(rel):.3g}" if rel else "")
            differing = [s for s in shared if values[s] != per_run[0][s]]
            first_diffs.append(str(differing[0]) if differing else ("none" if shared else ""))
        print(f"| max abs diff vs {labels[0]} | " + " | ".join(diffs) + " |")
        print(f"| max rel diff vs {labels[0]} | " + " | ".join(rel_diffs) + " |")
        print(f"| first differing step vs {labels[0]} | " + " | ".join(first_diffs) + " |")
        if args.stall_above is not None:
            bases, stalls = [], []
            for values in per_run:
                present = sorted(values[s] for s in steps if s in values)
                base = present[int(0.2 * (len(present) - 1))] if present else math.nan
                excess = [values[s] - base for s in steps if s in values and values[s] - base > args.stall_above]
                bases.append(f"{base:.{args.digits}g}")
                span = f", +{min(excess):.3g} to +{max(excess):.3g}" if excess else ""
                stalls.append(f"{len(excess)}/{len(present)} ({100 * len(excess) / max(len(present), 1):.0f}%{span})")
            print("| p20 | " + " | ".join(bases) + " |")
            print(f"| steps over p20 + {args.stall_above:g} | " + " | ".join(stalls) + " |")
    print(f"\nwrote {args.out}")


def main():
    args = parse_args()
    rows = read_rows(args)
    if args.summarize:
        write_summary(rows, args)
        return
    if args.step_table:
        write_step_table(rows, args)
        return
    if args.fit:
        write_fit(rows, args)
        return
    fig = draw_lines(rows, args) if args.lines else draw_bars(rows, args)
    if args.title:
        fig.suptitle(args.title, fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
