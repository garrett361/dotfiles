Read one delegated task you started. Use wait instead of polling. Read large results at resultPath. `summary`: its final result; `output`: the data its output schema asked for. A question blocks the worker and ends a wait: answer it with `answer` only when the answer follows from the task or the user's instructions; otherwise ask the user. A pending approval only the user can decide, from their own terminal; ask them.

Select assistant messages oldest first with messages (CLI: --messages SLICE): -1: last, -3: last three, : all, 0 first. The default result remains the last message.
