A daemon client delivers results and questions as messages naming the task. Use `dg status ID` for details.

dg stops the prime-agent session a worker starts when the worker ends; prime-agent saves its own sessions, and a failed start can leave a draft, whose cleanup the task result names (`prime-agent list`, then `prime-agent stop ID`).
