Follow the active or last `task` without collecting results. Print recent and new events until the `task` settles or its supervisor dies, then show the final status. Ctrl-C exits quietly.

Watch reads only recorded state, never contacts the supervisor or changes delivery or read state, and works from any shell.

--json prints one object per line for the header, events and final status.
