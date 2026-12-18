Launch one `worker` per `target`. task_id target status delivery depth max_depth. Exit 3 when a `task` awaits an answer or approval, 1 when a selected `task` ended failed, cancelled or interrupted.

Supply the brief on stdin or repeat --brief-file to join files with a blank line. No parent history. --cwd defaults here. --title takes 1 to 128 characters and names a fan-out group unless --group overrides it. The default title takes the first 60 characters of the first stripped brief line.

--permissions narrows target permissions. --effort must suit every target. --max-depth counts from orchestrator depth zero. --deadline cancels the `task` at its lifetime limit (seconds or s/m/h/d). --output-schema takes a JSON Schema file. Repeat --request-id to replay a launch.
