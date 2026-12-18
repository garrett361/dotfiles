Drain ready results, questions, approvals and stall notices or block for the next event. Without ids, each dg wait selects the tasks outstanding when it starts. Claude orchestrators wake when a background shell command finishes. --all waits for all selected tasks unless a question, approval or stall notice arrives.
--timeout DURATION (seconds or s/m/h/d) stops waiting without cancelling tasks.
Exit codes: 0 completed, 1 failed, cancelled or interrupted, 3 waiting on a question or approval, 4 timed out, 5 refused.

Use --group NAME to select the members of your named group.

Use --tree inside an agent to wake once per nested approval or stall. Only the user can approve from their terminal.

--fields a,b prints each settled task as a pointer plus those top-level fields of its structured result, instead of the result; read large results at result_path.
