Delegated task {task_id} is blocked on a question and cannot continue until it is answered.
Question: {question}
Choices: {choices}
Answer it with dg answer {task_id} --request {request_id}, giving --option CHOICE or the answer on stdin, when the answer follows from the task or the user's instructions; otherwise ask the user, then answer it. If it is no longer pending, it was answered or dismissed.
