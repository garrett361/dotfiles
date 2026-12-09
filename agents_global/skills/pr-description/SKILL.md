---
name: pr-description
description: Draft a PR description (short prose intro, bullets only if needed) from conversation context, git-tree parent branch, or branch diff, iterate with the user, then save the agreed text to a local markdown file. Use when asked to write/draft/update a PR description, or "/pr-description".
---

# PR Description

## 1. Gather context

Prefer sources in this order, stopping as soon as one gives enough to draft
from:

1. This conversation's own knowledge of what was just implemented, if the
   change being described was done earlier in this session.
2. Any commentary the user typed after `/pr-description`.
3. If this is a `git tree` stacked branch, run `git tree --json` and look up
   the current branch (`git branch --show-current`) in its `branches` array.
   If found, use that entry's `parent` field as the base instead of the
   repo's default branch: `git diff <parent>...HEAD`, `git log
   <parent>..HEAD`.
4. Otherwise diff/log against the repo's default branch: `git diff
   <base>...HEAD`, `git log <base>..HEAD`.
5. Only ask the user (via `AskUserQuestion` if available) if the scope or base is still
   unclear after the above.

State which source you used (e.g. "using this session's changes" / "diffing
against parent branch `foo`" / "diffing against `main`") so the user can
correct it early if it's wrong.

## 2. Draft

Repo rules (the repo's `AGENTS.md`, CONTRIBUTING, or PR template) override
this skill: any PR-body section a repo mandates (evidence lanes, checklists,
compliance statements) goes in verbatim, and this skill's minimal format
governs everything the repo doesn't mandate. Check for PR-body requirements
before drafting.

1-2 sentences in plain words a reader new to this code can follow: what the PR
does or solves and its effect, e.g. "This PR reduces the number of NCCL
communicators `ParallelDims` creates, saving up to 2.9 GiB per GPU with no
change in step time." For a fix, state what was broken and what it cost (a
failure, a wrong result, wasted time) in the same plain terms. Keep private
helpers, flags and variable names out of the first sentence; the second
sentence or the bullets name the mechanism. A reviewer who reads only the
first sentence should know what the PR changes and why it matters. Then a
plain bullet list, only if there are necessary PR details the prose didn't
cover. Never use section headers like `## Summary` for this part.

Write in a direct, active voice with the PR as the subject: "This PR gives RL
the same `pad_to_seq_len` flag that SFT supports", not "RL now has SFT's
`pad_to_seq_len` escape hatch". Name the actor and the action plainly
("This PR changes X to Y", "We ran Z"), and skip metaphors and labels like
"escape hatch" or "hot path" that stand in for saying what the code does.

Keep that list to roughly 3 bullets. Each bullet is one sentence of about
100 characters or less; add a second sentence only when it is load-bearing,
and never a third. Lead with what changed; when behavior changes, state what
the code did before and what it does now. A failed approach that shaped the
design gets its own bullet saying what was tried and why it failed. Cut
anything the prose already said, anything the diff shows plainly, and
file-by-file inventories. A detail that needs a paragraph belongs in the
code or in the PR conversation, not here.

Never mention that the PR is stacked, its parent PR, or its position in a
stack: GitHub's stack UI shows all of that, and the text would drift whenever
the stack changes.

Write each paragraph and each bullet as one unwrapped line, with no hard line
breaks inside it: GitHub renders long lines fine, and hard wraps make the text
painful to edit.

A results table beats prose when the claim is a measured change; it replaces
sentences rather than adding to them. Keep the whole description to one screen,
roughly 30 lines as rendered on GitHub, including any table.

When the change fits in a short before/after block of cartoon pseudocode (code
that keeps only the steps that matter and is not meant to run), include one.
Collapse helpers and boilerplate into one plainly named call, define any
shorthand in one line above the block, and annotate the lines that changed.
Keep it to about 10 lines; it replaces the prose it makes redundant and counts
toward the one-screen budget. If the real code reads much worse than the
cartoon, tell the user: the gap often points to a simplification worth making
before review.

For a perf PR, back the table with a profiler figure when one shows the
mechanism; follow the `profiling` skill's `reporting/figures.md` for how to make,
embed, and caption it. The figure and caption don't count toward the one-screen
budget.

A typical result, and the shape to aim for:

```markdown
The trainer's FP8 activation cast disagreed with vLLM's production CUDA op, and RL compares trainer and inference logprobs token by token, so the two quantizers added model-independent noise. This PR makes the trainer's cast bit-identical to vLLM's.

- Three kernels floor `amax` at `1e-10` and use `tl.math.div_rn` for scale and quotient. Triton's `/` lowers to multiply-by-reciprocal, one fp32 ULP off.
- The weight kernel is untouched: vLLM's weight path already matched at 100%.
- A new GPU test pins the equality; the trainer still imports vLLM nowhere.

| tensor | scales before | scales after |
|---|---|---|
| randn x1.0 | 41.0797% | 100.0000% |
```

Exception: add a `## Verification` section, but only when there's a
non-trivial verification step a reviewer wouldn't otherwise know to run,
e.g. a specific `uv run ...` command, a script, or a manual repro. Don't add
this section by default.

## 3. Iterate

Before showing the draft, re-read each bullet against the cap and cut it
down; a bullet that will not fit is usually two bullets or a detail worth
dropping. Show the draft in chat and revise based on feedback. Do not
write anything to disk until the user explicitly agrees on the text.

If you cannot reach the user (a subagent or non-interactive run), write
the draft to the file in step 4 anyway, never post it to a PR, and say in
your report that it is unreviewed so whoever can ask the user iterates it.

Perf numbers, scope caveats, and rejected alternatives are the usual overflow.
Offer them to the user as a follow-up PR comment rather than dropping them
silently.

## 4. Write the file

Find the repo root with `git rev-parse --show-toplevel` and write the agreed
text there as `PR.md` (GitHub-flavored markdown), since a stable default
name makes the draft easy to find and re-iterate on. If `PR.md` already exists,
ask the user (via `AskUserQuestion` if available) what filename to use instead rather than
guessing or overwriting. If the user named a file, use theirs instead of
the default. Report the path written.
