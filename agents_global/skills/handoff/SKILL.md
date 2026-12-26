---
name: handoff
description: Plan a task for a fresh agent and hand it off to a new worktree with a PLAN.md, or pick up and implement a handed-off plan in an existing worktree. Use when the user types "/handoff", asks to hand off or spin off work to a fresh worktree or agent, or asks to pick up or implement a handed-off plan. Not for ordinary planning when the same session will implement the work itself.
---

# Handoff

One session plans for a stranger and creates a fresh worktree with a plan file (default `PLAN.md`); a separate fresh session picks up that plan file and implements it with clean context. Read only the file for the selected mode: `plan.md` or `pickup.md`.

## Mode selection

Decide the mode once at the start of the session, in this order of precedence:

1. **A session that is already planning a handoff always finishes the handoff and stops (`plan.md`).** It reports the new worktree and never switches to pickup in the same session, even if the user then says "let's go", "start implementing", or asks to implement. The fresh agent implements; that is the point of a handoff.
2. **An explicit request to create or plan a handoff selects plan mode (`plan.md`).**
3. **An explicit request to pick up or implement a handed-off plan (including naming a specific plan file) selects pickup mode (`pickup.md`).** Use the plan file the user named, defaulting to `PLAN.md`; if it is not found, ask the user where it is and never fall back to planning.
4. **A bare `/handoff` inside a worktree that contains `PLAN.md` selects pickup mode (`pickup.md`).** A bare `/handoff` elsewhere selects plan mode (`plan.md`).
5. **On conflicting signals, ask.**

## When this skill does not apply

If, at the start, the user clearly wants this same session to plan and then implement, it is not a handoff. That exception applies only to the initial intent, never after a handoff plan exists.
