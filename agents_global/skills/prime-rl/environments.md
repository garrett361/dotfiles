# Building an RL or eval environment

Read the `AGENTS.md` and skills of [prime-envs](https://github.com/PrimeIntellect-ai/prime-envs) first: they cover environment design (tasks as data, no custom tools, prompting), where task data lives, and how to run evaluations. The verifiers API changes quickly, so check every call against the installed version's source and docs.

- Start from a validated prime-envs environment whose tasks have the same shape as yours, and copy its structure; see what its base classes do before reusing them.
- Build in small runnable steps (one task loading, then its image, setup, change capture, grading and grader checks, and only then a model), each with one check and one commit.
- Leave the agent no path to the answer: no history of the fix in its workspace, no shared image or file holding another task's solution, and hidden tests only in a separate grading sandbox.
- Grade only what the agent was meant to change: restore test files and test configuration from the starting state before running the hidden tests.
- Check the grader before any agent runs: for every task, the untouched starting state must fail and the reference solution must pass.
- Test isolation by fetching content from outside, not by opening a connection: a filter may accept connections and drop them later.
- Passing tests do not prove a fix: review traces afterwards for attempts to reach the answer and for code that special-cases the tests.
- Everything in the package ships when it is published, hidden tests included: decide visibility first.
