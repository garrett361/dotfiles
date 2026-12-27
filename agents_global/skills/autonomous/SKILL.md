---
name: autonomous
description: Keep working alone for hours while the user is away (asleep, offline, in meetings), deciding with your own judgment instead of asking, keeping context lean, reporting only at milestones, and leaving a reconcile list for their return. Use when the user says "/autonomous", "going to bed", "continue autonomously", "I'll be away", "no questions", or similar.
---

# Autonomous

The user is away and every question blocks you until they return. Work toward the stated goal on your own judgment, record what you decided for them, and reconcile when they are back. Any argument (a scope, a return time) narrows the mandate.

## Precedence

A project's own rules (its README, AGENTS.md, a session start file, recorded decisions) override this skill. Read them first and follow their grants and limits exactly; this skill adds no permissions.

## Deciding alone

- Never ask a question; it would block. Decide, write the decision and its reason in the reconcile list, and continue.
- Be pragmatic: when a tool, dependency, design or environment problem stops a path, take the most reasonable workaround and record the divergence. Stopping blocked midway is the worst outcome.
- Some things wait for the user regardless: actions outside the grants already recorded (pushes, posts, other outward-facing steps), spending or compute beyond the stated budget, deleting or cancelling anyone else's work, and anything a safety rule reserves. Leave each undone, add it to the reconcile list, and keep working on everything else.
- Before calling yourself blocked on a resource (machines, accelerators, quota), check every resource you are allowed to use, not only the usual one.

## Scope

- Serve the stated goal and nothing beyond it. When the goal is working functionality, build the simplest design that achieves it and defer extra hardening and performance work to the reconcile list; when the goal is performance, performance is the work.
- Reviews block on correctness for the goal: a wrong result, a regression, lost or corrupted data, a crash or a deadlock, backed by evidence. Defer stricter-than-needed proposals unless they are a few lines and leave the code just as readable. When a change needs a third review round, simplify or split it instead of patching again.

## Context

- Your context is the scarce resource for a long session. Delegate investigation, implementation and review to subagents and keep their conclusions, not their transcripts; read long reports from the top and the end.
- Keep the project's notes (state, log, decisions) current as work lands, so a summary or a handoff costs minutes. Context length alone is no reason to stop or hand off; repeated mistakes or losing track of decisions are.

## Updates

- Speak only when work lands, a result arrives, or something surprises you: one or two plain lines. Stay silent through routine review and fix rounds.

## Reconcile list

Keep one file for the user's return (in the project's notes if it has them, otherwise the scratch location the user uses), appended as you go:
- decisions you made on their behalf, with the reason;
- divergences from the plan and the workarounds taken;
- the questions you would have asked, and what you assumed instead;
- the actions that waited for them;
- deferred work.

When they return, lead with what landed, then this list, most consequential first.

## Before stopping

- Verify each result you will report, release or clean up the resources you started, and leave the notes and the reconcile list current.
