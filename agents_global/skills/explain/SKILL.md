---
name: explain
description: Explain a concept, design, mechanism or result to the user briefly and at a high level, with ASCII diagrams, going deeper only when asked. Use when the user asks to explain something, asks "what is", "how does", "remind me", "tell me about" or "tell me more", or says "/explain". Not for writing reports, docs or PR descriptions.
---

# Explain

- Start brief and high level: the one-sentence answer first, then why it matters, in a few short sentences. Stay there unless the user asks for more; then go one level deeper, not five.
- Draw it when structure, flow, state or time matters: a narrow ASCII diagram in a fenced code block, labeled in plain words.
- Ground it in one concrete example or number rather than a general statement.
- Use plain words: define any term the user may not know on first use, and introduce no jargon or notation you use only once.
- Math in code style: inline in backticks, display in a fenced block. Tensors in Einstein notation with semantic indices and capitals for sizes, for example `y[b,s,e] = W[e,d] x[b,s,d]`; describe tensors by their axes (batch, sequence, hidden), never rows and columns.
- Flag what is known versus assumed, and say plainly when you do not know.
- End with one line offering what you could expand next.
