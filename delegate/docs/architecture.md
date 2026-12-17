# Architecture

## 1. Components

```mermaid
%%{init: {"fontFamily": "system-ui, -apple-system, sans-serif", "flowchart": {"htmlLabels": false, "wrappingWidth": 160, "padding": 12}}}%%
flowchart TB
  O["ORCHESTRATOR
  your agent, e.g. Claude Code"]
  O -->|dg commands| OPS["dg CLI"]
  OPS <-->|Unix socket| SUP
  subgraph thread["one per worker thread"]
    SUP["Supervisor
    dg background process"]
    SM["State machine
    pure, no I/O"]
    SUP <--> SM
  end
  SUP -->|harness protocol| W["WORKER
  agent in its own session"]
  SUP --> ST[("State folder")]
  OPS --> ST
  SUP -.->|push results| O
  classDef agent fill:#2f5fb3,color:#ffffff,stroke:#2f5fb3
  class O,W agent
```

One surface, the CLI. No central daemon: each thread's supervisor is its own background process. The supervisor feeds inputs to the pure state machine and runs the effects it returns.

## 2. Concepts

```mermaid
%%{init: {"fontFamily": "system-ui, -apple-system, sans-serif", "flowchart": {"htmlLabels": false, "wrappingWidth": 160, "padding": 12}}}%%
flowchart TB
  O["ORCHESTRATOR"] --> T1["Thread A"]
  O --> T2["Thread B"]
  T1 --> K1["Task 1: start"]
  T1 --> K2["Task 2: queue"]
  T2 --> K3["Task 3: start"]
  K3 --> N["Thread B's worker
  acts as orchestrator"]
  N --> T3["Thread C"]
  N --> T4["Thread D"]
  T3 --> K4["Task 4: start"]
  T4 --> K5["Task 5: start"]
  classDef agent fill:#2f5fb3,color:#ffffff,stroke:#2f5fb3
  class O,N agent
```

- **Thread**: one worker conversation. After an idle timeout (default 1 hour) or `dg close`, its worker stops while the thread stays resumable on the next `dg queue` where the harness supports resume.
- **Task**: one request to a worker and its answer. `dg start` creates the first; each `dg queue` adds one. `dg steer` redirects the running task instead. Status, deadline, schema and result are per task.
- **Group**: a label over several tasks, to wait on together or view with `dg group NAME`.
- **Nested orchestrator**: a worker allowed to delegate; its threads belong to it and stop with it.

## 3. Task lifecycle

```mermaid
%%{init: {"fontFamily": "system-ui, -apple-system, sans-serif"}}%%
stateDiagram-v2
  [*] --> starting: start or queue
  starting --> active: thread free
  state active {
    [*] --> running
    running --> waiting: question
    waiting --> running: answer
  }
  active --> completed: finished
  active --> failed: error
  active --> cancelled: cancel, close
  active --> interrupted: orchestrator exit
  classDef final stroke-width:3px
  class completed, failed, cancelled, interrupted final
```

A `dg queue` waits in `starting` until the thread is free. `dg steer` redirects a running task without creating one. A deadline also cancels, and a task can be cancelled or fail before it starts. The four end states (heavy border) are final: to continue, queue a follow-up task in the same thread.

## 4. Commands

| Command | Role |
| --- | --- |
| `dg start TARGET` | start a worker with a brief (new thread, first task) |
| `dg queue ID` | queue a follow-up (new task in the same thread) |
| `dg steer ID` | redirect the running task |
| `dg answer ID` | reply to a worker's question |
| `dg wait` | collect the next result or event |
| `dg status ID` / `dg messages ID` | read one task / its worker's messages |
| `dg ls` / `dg group NAME` | list tasks / view one group |
| `dg cancel ID` / `dg close ID` | stop one task / stop the worker and its queue |
| `dg gc threads\|scratch\|metrics` | delete old records (dry run without `--apply`) |

The CLI is the only surface. `dg close` stops the worker and cancels running and queued tasks while leaving the thread resumable.

## 5. Code structure

Module and class names in `delegate/delegate/`.

### 5a. Modules

```mermaid
%%{init: {"fontFamily": "system-ui, -apple-system, sans-serif", "flowchart": {"htmlLabels": false, "wrappingWidth": 160, "padding": 12}}}%%
flowchart TB
  CLI["cli.py
  parsing, rendering"]
  subgraph ops["operations (dg command)"]
    DEL["delegate.py
    start, fan-out"]
    TASKS["tasks.py
    queue, steer, cancel, close, adopt"]
    WAIT["waiting.py
    wait"]
    LIST["listing.py
    ls, group, status, messages"]
    TGT["targets.py
    capabilities, models"]
    DOC["doctor.py
    doctor checks"]
  end
  CLI --> DEL
  CLI --> TASKS
  CLI --> WAIT
  CLI --> LIST
  CLI --> TGT
  CLI --> DOC
  DOC --> TGT
  OUT["output.py
  rendering, fields, files"]
  CLI --> OUT
  CTRL["control.py
  socket requests"]
  STORE[("store.py
  records, locks")]
  REG["registry.py
  wires harnesses, store, spawner"]
  DEL --> STORE
  TASKS --> CTRL
  TASKS --> STORE
  WAIT --> CTRL
  LIST --> STORE
  CTRL <--> SUP
  subgraph sup["supervisor process"]
    SUP["supervisor.py
    Supervisor"]
    MACH["machine.py
    pure state machine"]
    HAR["harnesses/
    one per harness"]
    SUP --> MACH
    SUP --> HAR
  end
  SUP --> STORE
  REG -.-> DEL
  REG -.-> SUP
```

### 5b. Main classes

```mermaid
classDiagram
  class Thread {
    owner
    target
    limits
    native_id
  }
  class Task {
    id
    status
    result
    supervisor
  }
  class Store {
    thread()
    task()
    save()
    lock()
  }
  class Supervisor {
    run()
    record()
  }
  class ThreadState {
    phase
    task
    queue
  }
  class Harness {
    worker
    orchestrator
  }
  class WorkerRole {
    open() Session
  }
  class Session {
    prompt()
    interrupt()
    respond()
    events()
  }
  class OrchestratorRole {
    push()
  }
  Thread "1" --> "*" Task
  Store --> Thread : persists
  Store --> Task : persists
  Supervisor --> ThreadState : steps
  Supervisor --> Store
  Supervisor --> Session : drives
  Harness --> WorkerRole
  Harness --> OrchestratorRole
  WorkerRole --> Session : opens
```

### 5c. One follow-up, end to end

```mermaid
sequenceDiagram
  participant O as Orchestrator
  participant C as dg queue (tasks.py)
  participant S as Supervisor
  participant M as machine.step
  participant W as Session
  participant D as Store
  O->>C: dg queue ID
  C->>S: SendRequest (Unix socket)
  S->>M: SendCmd
  M-->>S: new state, effects
  S->>D: Record (new task)
  S-->>C: Sent (task id)
  C-->>O: task id
  S->>W: Prompt
  W-->>S: events
  S->>M: each event
  M-->>S: Record, Push
  S->>D: Record (result)
  S-->>O: Push, or later dg wait reads it
```

Every input (a request, a worker event, a tick, the owner exiting) goes through `machine.step`, which returns the new state and a list of effects. `Supervisor` runs those effects (open, prompt, interrupt, respond, close, record, push) with timeouts. Status changes happen only in `machine.py`.
