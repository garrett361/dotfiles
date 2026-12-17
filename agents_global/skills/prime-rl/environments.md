# Building an RL or eval environment

Read the `AGENTS.md` and skills of [prime-envs](https://github.com/PrimeIntellect-ai/prime-envs) first: they cover environment design (tasks as data, no custom tools, prompting), where task data lives, and how to run evaluations. The verifiers API changes quickly, so check every call against the installed version's source and docs.

- Start from a validated prime-envs environment whose tasks have the same shape as yours, and copy its structure; see what its base classes do before reusing them.
- Build in small runnable steps (one task loading, then its image, setup, change capture, grading and grader checks, and only then a model), each with one check and one commit.
- Leave the agent no path to the answer: no history of the fix in its workspace, no shared image or file holding another task's solution, no target test already in the starting state (for example as an expected failure whose reason describes the fix), and hidden tests only in a separate grading sandbox.
- Grade only what the agent was meant to change: restore test files and test configuration from the starting state before running the hidden tests.
- A grading sandbox that rebuilds the starting state does not reproduce its identifiers: a fresh commit gets a new hash. Inside the grading sandbox, refer to the starting state by its own HEAD, not by IDs recorded in the agent's sandbox.
- Check the grader before any agent runs: for every task, the untouched starting state must fail and the reference solution must pass. Read which tests decide each result, so the untouched state must still run them (an empty change is a valid submission, not a failed one): an untouched state that also fails unrelated tests means the grading sandbox differs from where the tests were written (user and home directory, process handling, ignore rules lost when code is exported without its repository); fix the setup where you can, and exclude tests that fail at the start every time or most of the time: one random failure scores a correct fix 0.
- When mining tasks from a repository's history, reproduce each fix red and green in the grader's own image before writing its task, and exclude tests that fail at the start for a second fix bundled in the same commit: every fix of only the reported bug would fail them.
- Prepare the workspace as the user the agent runs as: caches, interpreters and tools that setup installs for another user are out of reach to the agent, and once the network closes they cannot be fetched again.
- Read a trace's tool outputs before its score: a 0 can be a broken tool or harness rather than the model. Grader checks and runs without tool calls cannot show this, so check any change to the agent's user, home directory or tools with a real model run.
- Record each grading step's exit code and output tail in the trace: a reward of 0 does not say which step failed.
- Before comparing models, check each one's infrastructure errors, timeouts and early stops (a turn ending on an unexecuted tool call, an empty patch): a rate limit, a slow endpoint or a harness incompatibility looks like low skill. Cap concurrency below the endpoint's limit and enable rollout retries.
- Test isolation by fetching content from outside, not by opening a connection: a filter may accept connections and drop them later.
- Passing tests do not prove a fix: review traces afterwards for attempts to reach the answer and for code that special-cases the tests.
- Everything in the package ships when it is published, hidden tests included: decide visibility first.
