# Architecture

## 1. Components

```mermaid
%%{init: {"fontFamily": "system-ui, -apple-system, sans-serif", "flowchart": {"htmlLabels": false, "wrappingWidth": 160, "padding": 12}}}%%
flowchart TB
  O["ORCHESTRATOR
  your agent"]
  O -->|dg commands| OPS["dg CLI"]
  OPS <-->|Unix socket| SUP
  subgraph thread["one per worker"]
    SUP["Supervisor
    dg background process"]
    SM["State machine
    pure, no I/O"]
    SUP <--> SM
  end
  SUP -->|harness protocol| W["WORKER
  worker session"]
  SUP --> ST[("State folder")]
  OPS --> ST
  SUP -.->|push results| O
  classDef agent fill:#2f5fb3,color:#ffffff,stroke:#2f5fb3
  class O,W agent
```

One surface, the CLI. No central daemon: each worker's supervisor is its own background process. The supervisor feeds inputs to the pure state machine and runs the effects it returns. Supervisors on the same `proxy` `route` share a local process that exits when its last user disconnects.

## 2. Concepts

```mermaid
%%{init: {"fontFamily": "system-ui, -apple-system, sans-serif", "flowchart": {"htmlLabels": false, "wrappingWidth": 160, "padding": 12}}}%%
flowchart TB
  O["ORCHESTRATOR"] --> T1["Worker neon.b"]
  O --> T2["Worker astra.c"]
  T1 --> K1["Task neon.b.1: start"]
  T1 --> K2["Task neon.b.2: queue"]
  T2 --> K3["Task astra.c.1: start"]
  K3 --> N["Worker astra.c
  acts as orchestrator"]
  N --> T3["Worker neon.d"]
  N --> T4["Worker astra.e"]
  T3 --> K4["Task neon.d.1: start"]
  T4 --> K5["Task astra.e.1: start"]
  classDef agent fill:#2f5fb3,color:#ffffff,stroke:#2f5fb3
  class O,N agent
```

- **Worker**: one conversation. After an idle timeout (default 1 hour) or `dg close`, the worker stops; the next `dg queue` resumes it when the harness supports resume and saved a session ID.
- **Task**: one request to a worker and its answer. `dg start` creates the first; each `dg queue` adds one. `dg steer` redirects the running task instead. Status, deadline, schema and result are per task.
- **Group**: a label over several tasks, to wait on together or view with `dg group NAME`.
- **Nested orchestrator**: a worker allowed to delegate; its workers belong to it and stop with it.

## 3. Task lifecycle

```mermaid
%%{init: {"fontFamily": "system-ui, -apple-system, sans-serif"}}%%
stateDiagram-v2
  [*] --> starting: start or queue
  starting --> active: worker free
  state active {
    [*] --> running
    running --> waiting: question, approval
    waiting --> running: all resolved
  }
  active --> completed: finished
  active --> failed: error
  active --> cancelled: cancel, close
  active --> interrupted: orchestrator exit
  classDef final stroke-width:3px
  class completed, failed, cancelled, interrupted final
```

A `dg queue` waits in `starting` until the worker is free. `dg steer` redirects a running task without creating one. A task stays in `waiting` until all pending questions and approvals are resolved. A deadline also cancels, and a task can be cancelled or fail before it starts. The four end states (heavy border) are final: to continue, queue a follow-up task in the same worker.

## 4. Commands

| Command | Role |
| --- | --- |
| `dg start TARGET` | start a worker with a brief (first task) |
| `dg queue WORKER_ID` | queue a follow-up (new task for the same worker) |
| `dg steer WORKER_ID` | redirect the running task |
| `dg answer WORKER_ID` | reply to a worker's question |
| `dg approve WORKER_ID` / `dg deny WORKER_ID` | decide a permission request |
| `dg watch WORKER_ID` | follow the active or last task |
| `dg wait [TASK_ID ...]` | collect the next result or event |
| `dg status TASK_ID` / `dg messages TASK_ID` | read one task / its worker's messages |
| `dg ls` / `dg group NAME` | list tasks / view one group |
| `dg cancel TASK_ID` / `dg close WORKER_ID` | stop one task / stop the worker and its queue |
| `dg gc threads\|scratch\|metrics` | prune old records, scratch, or metrics (dry run without `--apply`) |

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
    queue, steer, status, stop"]
    WAIT["waiting.py
    wait"]
    LIST["listing.py
    ls, group, messages"]
    TGT["targets.py
    capabilities"]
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
  TSV, JSON Lines, observations"]
  CLI --> OUT
  CTRL["control.py
  socket requests"]
  STORE[("store.py
  records, locks")]
  REG["registry.py
  wires deps"]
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
  SUP --> OUT
  OUT --> STORE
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
    open()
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
  participant O as Caller
  participant C as dg queue
  participant S as Supervisor
  participant M as machine
  participant W as Session
  participant D as Store
  O->>C: dg queue neon.b
  C->>S: SendRequest
  S->>M: SendCmd
  M-->>S: new state, effects
  S->>D: Record (new task)
  S-->>C: Sent (neon.b.2)
  C-->>O: neon.b.2
  S->>W: Prompt
  W-->>S: events
  S->>M: each event
  M-->>S: Record, Push
  S->>D: Record (result)
  S-->>O: Push / dg wait
```

The CLI and supervisor share `output.py`. The store publishes immutable results and views in the `task` folder, independently of scratch. `dg gc threads` collects these with the `worker` and expires separate reports by age.

Every input (a request, a worker event, a tick, the owner exiting) goes through `machine.step`, which returns the new state and a list of effects. `Supervisor` runs those effects (open, prompt, interrupt, respond, close, record, push) with timeouts. Status changes happen only in `machine.py`. The supervisor publishes result files and requested views before recording delivery. A publication failure leaves the prior receipts intact.
