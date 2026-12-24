# Performance investigation reports

Use this file together with SKILL.md when a report explains why a specific setup (a cluster, a parallel layout, a training or inference run) performs as it does and what would make it faster. SKILL.md's rules still apply; this file adds the page shape and the figures that answer that question.

## Summary cards

Four cards, in this order, each tagged measured or modeled:

- **Bottleneck:** what limits throughput today, with the measured and modeled time per unit of work (step, micro batch, request).
- **Cause:** the mechanism behind it and its cost in the same unit.
- **Fix:** the change that removes it, with the expected time and utilization (MFU or throughput) after it.
- **Then:** what limits once the fix lands, so nobody expects the fix to keep paying.

## Scope table

Open with a two-column table (setting, value) instead of a prose paragraph: hardware and interconnect, parallel layout, work per device (tokens, batch, sequence length), numerics, evidence sources, and what was not covered. Define each term of art in the value cell at first use.

## Main body, one figure or table per finding

Give each section a short topic heading and state its finding in the lead sentence, with the number that carries it (heading "Removing X", lead "Removing X cuts a step from 10 s to 7 s"). Use the figures below in this order when they apply; skip any that do not.

1. **Time breakdown by configuration.** Horizontal stacked bars, one per configuration (today first, then the proposed ones), split into the components the model separates: compute, communication not hidden by compute, the cause's share, serial parts. Overlay measured values from production as thin markers, so model and measurement sit on one axis. Label each bar's total.
2. **Utilization against work size.** Utilization (MFU or throughput) on the y axis against work per device on a log x axis, one curve per configuration, horizontal ceilings for the compute limit with today's kernels and with kernels at their roofline, and today's and the proposed operating points as dots with an arrow for the move. Label the point where communication hides behind compute in plain words ("hidden from ~35k tokens per GPU"), not as a knee or ridge.
3. **Mechanism cartoon.** An inline diagram of the cause, one panel per state, with the quantity that matters labeled on it.
4. **Options table.** One row per way to remove the cause: time, utilization, numerics (same or changes), cost and risk. Reference row first, then rows ordered by result.
5. **Compute breakdown, two charts in the same row order.** First, seconds over ideal per kernel group (where the time goes); second, share of roofline reached per group, with a 100% line (how far each is from the hardware). Leave waits that are not kernels out of the second chart and say so.
6. **Measured fixes table.** Change, delta on the test setup, extrapolation to the full setup with the scaling stated, numerics and status (bit-identical, prototype, single run).
7. **Evidence from production runs.** A table of each production observation that bears on the conclusion, with its reading (supports, inconclusive, against) and a link to the run. Keep contrary evidence in the main body.

Close the main body with "What would change the picture": the decisive test first.

## Appendix

- **Model as code-style math:** a symbol list with values and units, the formulas, the numbers plugged in, and the rule of thumb they give.
- **Per-kernel roofline:** achieved FLOP/s against FLOP per byte, log-log, roofs at measured device rates, one dot per kernel group colored by share of roof, with a table that also lists memory-only groups in bytes per second.
- **Model against production:** a table with run links, the modeled and measured values, and how each measured value was obtained.
- **Method and limits**, then **Superseded** results, one line each.

## Style for this kind of report

- **Units and basis:** state the unit of work once (per device, per step or micro batch, with or without the optimizer) and keep it on every number.
- **Same basis:** compare a model and a measurement only on the same basis (a fit slope against a slope, a median with the optimizer against a model with it). Note which runs share code.
- **Bottleneck arithmetic:** when a phase takes the larger of two overlapped times, a change to the smaller one is hidden; never add such deltas to the total.
- **Precise names:** disambiguate terms the readers use for other things (for example "expert padding", not "padding"), and keep one name per quantity across text, labels and tooltips.
- **Run names:** describe runs by what they are ("current 24-node run") and link them; keep internal run labels out of the text.
- **Color:** give the cause one color and use it in every figure; draw measured values as markers, distinct from modeled bars.
- **Collapsed tables:** put a collapsed table under every chart.

## Before publishing

Run the two reviewers from SKILL.md. Give the numbers reviewer the source files for every figure, including the data arrays inside the page's script.
