dg delivers results and questions for tasks you delegated as messages from a daemon client; each names its task, so act on it and read it with `dg status ID`.

dg stops the prime-agent session a worker starts when the worker ends; prime-agent saves its own sessions, and a failed start can leave a draft, whose cleanup the task result names (`prime-agent list`, then `prime-agent stop ID`).
