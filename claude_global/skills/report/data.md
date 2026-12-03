# Reports on data

Read with `SKILL.md` when the report is about what is in a dataset.

- Show real examples: copy short excerpts word for word, one for each kind of problem, a few lines each. Give each its source, repository, file path and document ID. If you measured something for every token or line, show the measurement across the whole excerpt, not on one picked token. Label excerpts that have no measurement.
- List the problems in one table, with columns for the problem in plain words, how much of the data source it covers, how much of the whole training run that is (the source's share times its weight in the training mix), what was measured about it, and a possible fix. Say what each percentage is a percentage of, and note where rows overlap.
- Base how common something is on a random sample of the whole source. Compute uncertainty by resampling documents, not tokens, since tokens in one document are not independent. If the sample oversampled some groups, reweight them back to their true sizes, show how many documents each figure rests on, and flag figures that rest on only a handful.
- When a simple text measure (repetition, compressibility) stands in for the thing you care about, show how well it matches the real measurement: how much of the real thing it catches and how much of what it flags is real. Don't count a measure as evidence when it was picked because its total matched.
