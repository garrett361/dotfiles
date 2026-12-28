---
name: prime-rl
description: Personal conventions for prime-rl work that the repo's own skills don't cover. Use when the user asks for end-to-end tests, A/B comparisons, parity checks, benchmarks, or any other measurement of a prime-rl change. Also use when reviewing a prime-rl PR or branch, or asked for an independent review of one. Also use when discussing or reviewing the RL system's design, resilience, or component responsibilities. Also use before pushing or posting anything to the public prime-rl repo. Also use when building, validating or evaluating an RL or eval environment.
---

# prime-rl conventions

Paths in this skill are relative to this skill's directory. Explaining why one arm is faster belongs to the profiling skill (`../profiling/SKILL.md`).

## Hard rules

- **Nothing private goes public.** prime-rl is a public repo. Anything pushed or posted to it (commits and branch files, including `benchmarks/scripts/`; PR descriptions; review bodies and inline comments; issues) must not name internal or unreleased models, internal run names or IDs, private W&B or dashboard links, cluster names or hostnames, private repos, internal documents, or customers and partners, and must not contain credentials or tokens. Before each push or post, check the exact text and files for these, and ask the user when something might be private.
- **Testing code goes in the branch history:** every file a test or benchmark uses to produce reported results (configs, drivers, mocks or patches, analysis scripts, the report and result tables) is committed to the branch under test, under `benchmarks/scripts/<topic>/`. Unless it should ship, delete it in a separate commit before opening the PR, so the PR's diff never shows it. Never rebase or amend it away. This keeps the code behind every reported number reachable at a commit, which a squash merge still leaves out of `main`. Link the adding commit from the PR description where the results are discussed. Harness defaults must not embed private paths or run names: take output directories from an argument or environment variable.

## Pick the doc by the question

Read only what the matching line names.

End-to-end A/B tests of trainer changes (`e2e.md`):
- What run matrix to confirm before launching, and which workloads to run? `e2e.md`, opening and "Workloads".
- The change makes more code compile (removes a graph break, edits a custom op fake, changes the compile layout)? `e2e.md`, "Compile-path changes: add a CP arm on dynamic lengths".
- How to set up each run (offloading, checkpoints, step count, `model.ep`, hardware, frozen arms, harness commits, noise floor)? `e2e.md`, "Run hygiene".
- What to report? `e2e.md`, "Reporting".

Reviewing a prime-rl PR (`review.md`):
- Which commit and sources to read, the tmux pane layout for the user's own read, the PR description, scope and pinned versions? `review.md`, "Gather".
- Whether to run tests, builds, submodule updates, scratch scripts or allocations during a review? `review.md`, "Running code".
- Which reviewer lenses to fan out (correctness, claims, evidence, conventions)? `review.md`, "Review".
- The verdict, which findings to report, and the review file's location, skeleton and writing style? `review.md`, "Report".
- Answering the user's comments on the PR, which often arrive in bursts, and drafting their GitHub comments? `review.md`, "The user's comments".
- Going through findings with the user, and posting inline comments as one pending GitHub review? `review.md`, "Walkthrough and pending inline comments".
- What became of the user's earlier review comments? `review.md`, "Follow-up review: tracking the user's earlier comments".

RL system design:
- Does a design or PR keep the system's desired invariants, and which are enforced, gaps or still desired? `invariants.md`; update statuses as code changes.
- Which public prime-rl PRs move toward, conflict with or inform the design? `prs.md`; refresh states when reading and update notes as discussions conclude.

Environments:
- Building, validating or evaluating an RL or eval environment? `environments.md`.

## Editing this skill

- `invariants.md` and `prs.md` stay short, high level and human readable: no internal model or run names, no links to private repos, artifacts or internal documents (only public prime-rl PRs), no hard-to-verify measurements, and if a doc passes 100 lines, discuss simplifying or splitting it before adding more.

## Supporting files

- `e2e.md`: workloads, run hygiene, and reporting for end-to-end A/B tests of trainer changes.
- `review.md`: how to review a prime-rl PR branch, including a follow-up on the user's earlier comments.
- `invariants.md`: desired invariants of the RL system, with status.
- `prs.md`: public prime-rl PRs relevant to the RL system's design, with their relation to it.
- `environments.md`: principles for building an RL or eval environment.
