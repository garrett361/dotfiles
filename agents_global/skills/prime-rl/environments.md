# Building an RL or eval environment

Read the `AGENTS.md` and skills of [prime-envs](https://github.com/PrimeIntellect-ai/prime-envs) first: they cover environment design (tasks as data, no custom tools, prompting), where task data lives, and how to run evaluations. The verifiers API changes quickly, so check every call against the installed version's source and docs.

- Start from a validated prime-envs environment whose tasks have the same shape as yours, and copy its structure; see what its base classes do before reusing them.
- Build in small runnable steps (one task loading, then its image, setup, change capture, grading and grader checks, and only then a model), each with one check and one commit.
- Leave the agent no path to the answer: no history of the fix in its workspace, no shared image or file holding another task's solution, and hidden tests only in a separate grading sandbox.
- Grade only what the agent was meant to change: restore test files and test configuration from the starting state before running the hidden tests.
- A grading sandbox that rebuilds the starting state does not reproduce its identifiers: a fresh commit gets a new hash. Inside the grading sandbox, refer to the starting state by its own HEAD, not by IDs recorded in the agent's sandbox.
- Check the grader before any agent runs: for every task, the untouched starting state must fail and the reference solution must pass. Read which tests decide each result, so the untouched state must still run them (an empty change is a valid submission, not a failed one): an untouched state that also fails unrelated tests means the grading sandbox differs from where the tests were written (user and home directory, process handling, ignore rules lost when code is exported without its repository); fix the setup where you can, and exclude only tests that fail at the start every time.
- Record each grading step's exit code and output tail in the trace: a reward of 0 does not say which step failed.
- Test isolation by fetching content from outside, not by opening a connection: a filter may accept connections and drop them later.
- Passing tests do not prove a fix: review traces afterwards for attempts to reach the answer and for code that special-cases the tests.
- Everything in the package ships when it is published, hidden tests included: decide visibility first.
