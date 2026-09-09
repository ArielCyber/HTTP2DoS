# 🏦 Multi-Agent Banking Simulation System

> **Recommended Python version:** 3.12.7

This project simulates multiple human-like banking users interacting with a banking API, using LangChain, LangGraph, and LangSmith for orchestration, reasoning, and observability.

## Features
- **Multi-agent simulation**: Each agent has a unique persona and memory.
- **OpenAPI backend**: All actions use a real banking API (see `api/openapi-schema.yaml`).
- **LangGraph orchestration**: Agents and coordinator are wired as nodes in a state graph.
- **LangSmith tracing**: All agent steps and state transitions are logged for debugging and analysis.

## Project Structure
```
muti-agents/
├── agents/
│   ├── base_agent.py
│   ├── user_agent_alice.py
│   ├── user_agent_bob.py
│   └── coordinator.py
├── tools/
│   └── bank_api_tools.py
├── graph/
│   └── bank_state_graph.py
├── config/
│   └── agent_profiles.json
├── main.py
├── requirements.txt
└── README.md
```

## Setup
1. **Create and activate a virtual environment (recommended):**
   - On Windows:
     ```sh
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```sh
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - **Make sure your Python version is 3.12.7.**
2. **Install requirements:**
   ```sh
   pip install -r requirements.txt
   ```
3. **Set environment variables for OpenAI and LangSmith (see below).**
4. **Run the simulation:**
   ```sh
   python main.py
   ```

## Environment Variables
```
OPENAI_API_KEY=...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT="bank-agent-simulation"
LANGSMITH_API_KEY=...
```

## Database Setup: PostgreSQL for Simulation Logs

This project logs all agent actions and simulation events to a PostgreSQL database.

### 1. Environment Variables
Add the following to your `.env` file (already included):

```
DB_NAME=virtualbankagents
DB_USER=postgres
DB_PASSWORD=postgres
DB_HOST=localhost
DB_PORT=5432
```

### 2. Start PostgreSQL with Docker

If you **do not** already have a local Postgres Docker container running:

```sh
docker run --name virtualbankagents-postgres -e POSTGRES_DB=virtualbankagents -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -p 5432:5432 -d postgres:16
```

If you **already have a Postgres container running on port 5432**:
- Use a different port and database name to avoid conflicts. For example:

```sh
docker run --name virtualbankagents-postgres-alt -e POSTGRES_DB=virtualbankagents2 -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -p 5433:5432 -d postgres:16
```
- Update your `.env` accordingly:
```
DB_NAME=virtualbankagents2
DB_PORT=5433
```

### 3. Database Migrations
This project will automatically create the required tables on first run if they do not exist.

### 4. Viewing the Database
You can connect to the database using any Postgres client (e.g., DBeaver, TablePlus, psql) with the credentials in your `.env` file.

## How it Works
- The coordinator agent receives tasks and routes them to user agents or the core bank agent.
- User agents (e.g., Alice, Bob) simulate real users with distinct goals and behaviors.
- All banking actions (check balance, transfer, etc.) are performed via the OpenAPI client and exposed as LangChain tools.
- The system runs for multiple time steps, logging all actions and state transitions via LangSmith.

## Reference
- Inspired by the LangGraph-based system in `ws/Virtual-Bank/agents/`.
- See `api/openapi-schema.yaml` for the full banking API spec. 



## Multi-Agent Simulation Graph

The project ships with an optional *bank-agent simulation* built on **LangGraph**.  
It generates realistic traffic by letting synthetic personas interact with the API through a graph of specialised agents.

### Topology

```
            ┌────────┐
            │  END   │
            └───▲────┘
                │ (when proxy returns "end_session")
                │
        ┌───────┴────────┐
        │    proxy       │   ← hub (ProxyAgent)
        └───────┬────────┘
                │ conditional edge — decides next action
  ┌─────────────┼────────────────────────────────────────────────────────┐
  │             │                                                     │
  ▼             ▼                                                     ▼
action_A   action_B   …   action_N  (30+ specialised ActionAgents)
  │             │                                                     │
  └─────────────┴─────────────────────────────────────────────────────┘
                │ deterministic edge
                ▼
            (back to proxy)
```

* Every session starts at **proxy**.  
* The *ProxyAgent* analyses persona goals and session history, then sets `state["action"]`.  
* **Conditional edges** route to the chosen *ActionAgent* or to **END**.  
* After an action finishes, a **deterministic edge** returns to **proxy**, closing the loop.

### Router Logic (`route_action`)

`graph/bank_state_graph.py` houses the router that enforces minimal chronology while keeping the topology unchanged.

State additions:

```python
jwt: Optional[str]           # set after successful login
last_ids: Dict[str, str]     # ids produced by POSTs for later steps
required_action: Optional[str]  # one-shot override from an agent
```

Routing steps:

1. **Forced action** – if `required_action` is set, clear it and jump there.  
2. **Auth pre-req** – if no `jwt` is stored and the desired action isn’t `user_login`, force `user_login`.  
3. **Validation** – if the action isn’t a registered node, route to **END**.

These checks guarantee that workflows which *must* follow a sequence (e.g., `login → verify`, `POST /accounts/ → GET /accounts/{id}/`) occur in the correct order without altering the graph’s structure.

### Extending Chronology

For longer wizards you can either:

* Extend `route_action` with additional guards, or  
* Build a dedicated sub-graph and call it from an action node.

---

## Simulation Orchestrator (`main.py`)

The script at `muti-agents/main.py` drives the entire real-time simulation loop.  
It does **not** implement any banking logic itself; instead it:

1. Builds the graph once with `build_graph()`.  
2. Loads synthetic personas from `config/accounts_bootstrapped.json` into an in-memory
   `user_states` dictionary, which becomes the single source-of-truth for balances,
   goals and history throughout the run.  
3. Creates a `SchedulerAgent` that decides which users should take a turn on each tick.  
4. Enters an **infinite loop** that every *TICK_INTERVAL_SECONDS* (default `5` s):
   - Produces a human-readable timestamp for logs.
   - Asks the scheduler which users are “active” this tick, including reasons for rejections.  
   - Builds `all_users_summary` so each agent can reason about family members and other users.  
   - Launches concurrent `run_simulation_turn` tasks (one per active user) which call
     the compiled graph asynchronously with a per-user initial state.  
   - Waits for all tasks to finish, then sleeps until the next tick.

Key runtime parameters:

```python
TICK_INTERVAL_SECONDS = 5        # how often the scheduler runs
RECURSION_LIMIT = 100            # max steps inside a single graph invocation
HUMANITY_SCORE = env("HUMANITY_SCORE", 5)  # influences SchedulerAgent selection
```

Because each invocation of the graph loops internally until `end_session`, the
outer orchestrator remains simple: *decide who plays*, *invoke graph*, *repeat*.

---

## Synthetic Users (`accounts_bootstrapped.json`)

The file `config/accounts_bootstrapped.json` bootstraps **ten** pre-made personas
for the simulation.  Each entry contains:

```jsonc
{
  "id": "sophia_4508d933",      // stable internal id
  "username": "sophia4508d933", // API credentials
  "password": "sophia_pwd_...", 
  "name": "Sophia Nguyen",      // full name for logs
  "narrative": "...",           // back-story
  "traits": ["credit card debt", "tech-savvy"],
  "goals":  ["maintain positive balance", "buy a house"],
  "accounts": [                  // starting bank accounts
    { "account_id": "412011588307", "account_type": "CURRENT", "balance": 2140.93 }
  ],
  "family_member": {             // optional link to another persona
    "related_to": "camila_71a5a9f9",
    "relation_type": "family"
  },
  ... additional demographic metadata ...
}
```

The graph’s action agents update **balances**, **transactions**, and **history**
in-place within this dict, so state persists across ticks without a database.

---

## Testing & Analysis

### Single Request Test for HTTP/2 Frame Analysis

For debugging and analyzing HTTP/2 frame structures in isolation, you can send a single login request:

```sh
# Clear existing CSV captures for clean analysis
rm ../captures/api-http-frames.csv

# Run single request test (requires root for IP binding)
docker compose run --rm --user root persona-runner python test_single_request.py

# Analyze the results
tail -20 ../captures/api-http-frames.csv
```

This test script:
-  Sets up persona IP binding (`172.21.0.109` for `ethan85dd48b0`)
-  Sends exactly one HTTP/2 login request
-  Shows the complete transaction flow in CSV format
-  Perfect for studying HTTP/2 frame patterns, stream IDs, and persona IP spoofing

The resulting CSV will show the isolated HTTP/2 transaction with true persona source IPs for Low-Slow DoS research analysis.

---