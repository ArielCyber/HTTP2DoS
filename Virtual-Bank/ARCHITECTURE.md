# Virtual Bank Dataset Architecture (HTTP/2 Experiment)

This document describes how our experiment dataset is produced by inspecting real network traffic generated against a patched HTTP/2 version of the public Virtual Bank project.

- Base project (public): `https://github.com/GoldenThrust/Virtual-Bank`
- This workspace patch: adds HTTP/2 transport/capture and multi-agent traffic generation in [`muti-agents/`](muti-agents)

## 1) Goal and Scope

The dataset is built from packet/frame-level observation of Virtual Bank traffic under synthetic user behavior and low/slow attack conditions.

What this document covers:

1. Virtual Bank runtime architecture.
2. HTTP/2 setup and transport path.
3. Agent orchestration pipeline (persona generation + dispatch).
4. Graph/swarm structure (node types, links, per-node APIs, models).
5. Captured dataset artifacts and flow from traffic to files.

## 2) System Architecture (Service Level)

Core stack in [`docker-compose.yml`](docker-compose.yml):

- `api`: Django + DRF app served by Hypercorn over TLS (`:8031`)
- `client`: Django client app served by Hypercorn over TLS (`:8041`)
- `db`: PostgreSQL 17
- `redis`: Redis
- `api-proxy`: NGINX TLS terminator/proxy (`:444 -> :443`, `listen ... http2`)
- `client-proxy`: NGINX TLS terminator/proxy (`:443`, `listen ... http2`)
- `api-tcpdump` / `client-tcpdump`: packet capture sidecars

Multi-agent stack in [`muti-agents/docker-compose.yml`](muti-agents/docker-compose.yml):

- `persona-runner`: runs [`muti-agents/main.py`](muti-agents/main.py)
- `envoy`: multi-IP routing/proxy (`:8080`) with HTTP/2 upstream
- `langgraph-server` (optional dev server): exposes graph for inspection/dev

```mermaid
flowchart LR
    subgraph SimNet["Docker network: sim_net"]
        PR["persona-runner\n(main.py)"]
        EV["envoy:8080\nhttp2 upstream"]
        AP["api-proxy (NGINX)\n443 ssl http2"]
        API["api (Django + Hypercorn)\n8031 TLS"]
        CP["client-proxy (NGINX)\n443 ssl http2"]
        CL["client (Django + Hypercorn)\n8041 TLS"]
        DB[("PostgreSQL")]
        RD[("Redis")]
        AT["api-tcpdump"]
        CT["client-tcpdump"]
    end

    PR -->|"HTTP/2 + X-Persona-Ip"| EV
    EV -->|"HTTP/2 over TLS"| AP
    AP --> API
    CP --> CL

    API --> DB
    API --> RD
    CL --> DB
    CL --> RD

    AT -.captures.-> AP
    CT -.captures.-> CP
```

## 3) HTTP/2 Patch and Transport Path

HTTP/2 is enforced at several layers:

1. NGINX listeners are configured with `listen 443 ssl http2`:
   - [`proxy/api-nginx.conf/nginx.conf`](proxy/api-nginx.conf/nginx.conf)
   - [`proxy/client-nginx.conf/nginx.conf`](proxy/client-nginx.conf/nginx.conf)
2. Agent requests use PycURL with `CURL_HTTP_VERSION_2_0`:
   - [`muti-agents/utils/http_utils.py`](muti-agents/utils/http_utils.py)
3. Envoy cluster enables HTTP/2 upstream:
   - [`muti-agents/envoy.yaml`](muti-agents/envoy.yaml), `http2_protocol_options: {}`
4. API/client app servers use Hypercorn TLS endpoints:
   - [`docker-compose.yml`](docker-compose.yml)

Traffic identity simulation:

- Persona IP is deterministic per username: `sha1(username) -> [SIM_NET_START, SIM_NET_START+SIM_NET_SIZE)`
- Default range in code: `172.21.0.101-172.21.0.199`
- Request header `X-Persona-Ip` is added and also interface binding is attempted

## 4) Agent-Orchestration Pipeline (Requested 2-Step Flow)

### Step 1: Persona generation

- Personas are represented in [`muti-agents/config/agent_profiles.json`](muti-agents/config/agent_profiles.json).
- Current snapshot size: **550 personas**.
- Each persona includes narrative, traits, goals, demographics, and credentials.

### Step 2: Dispatch agent invokes user operations

- Bootstrap stage: [`muti-agents/bootstrap_accounts.py`](muti-agents/bootstrap_accounts.py)
  - Auth as admin
  - Register users
  - Create user accounts via API
  - Persist real account numbers to [`muti-agents/config/accounts_bootstrapped.json`](muti-agents/config/accounts_bootstrapped.json)
- Runtime stage: [`muti-agents/main.py`](muti-agents/main.py)
  - `SchedulerAgent` picks active users
  - **Dispatch agent** = `ProxyAgent`, which selects the next action node
  - Graph loops until `end_session`
  - Current code sets `TICK_INTERVAL_SECONDS = 0` (continuous scheduling loop)

```mermaid
flowchart TD
    A["Persona Generation\nagent_profiles.json"] --> B["bootstrap_accounts.py\n(register + create accounts)"]
    B --> C["accounts_bootstrapped.json\n(real account IDs)"]
    C --> D["main.py persona-runner"]
    D --> E["SchedulerAgent\nselect active users"]
    E --> F["ProxyAgent (Dispatch Agent)\nchoose next action"]
    F --> G["Action Node (API call or stub)"]
    G --> F
    F -->|"end_session"| H["Session End"]
```

## 5) Graph Structure, Swarm Pattern, Nodes, and Links

Graph implementation:

- [`muti-agents/graph/bank_state_graph.py`](muti-agents/graph/bank_state_graph.py)
- LangGraph declaration: [`muti-agents/langgraph.json`](muti-agents/langgraph.json)

Topology:

- Entry node: `proxy`
- Action nodes: **33**
- End state: `end_session` -> `END`
- Edge model:
  - Conditional edges from `proxy` to one selected action or `end_session`
  - Deterministic edge from each action node back to `proxy`

Swarm pattern:

- Macro-swarm: all personas in memory (550 current snapshot)
- Per-tick sub-swarm: scheduler-selected active users
- Per-user session micro-swarm: `ProxyAgent + selected action agents` looping until `end_session`

```mermaid
flowchart LR
    S((Start)) --> P["proxy\n(Dispatch Agent)"]
    P -->|"conditional route_action"| A["33 action nodes"]
    A -->|"deterministic edge"| P
    P -->|"end_session"| E((END))
```

Routing guardrails (`route_action`):

1. `required_action` override (forced next node).
2. If missing JWT, force `user_login`.
3. If unknown action, terminate to `end_session`.

## 6) Agent Types, Models Used, and Node APIs

### LLM-powered orchestration agents

1. `SchedulerAgent` ([`muti-agents/agents/scheduler_agent.py`](muti-agents/agents/scheduler_agent.py))
   - Model env: `SCHEDULER_MODEL_NAME`
   - Role: activate users per tick with realism constraint (`HUMANITY_SCORE`)
2. `ProxyAgent` (dispatch agent) ([`muti-agents/agents/proxy_agent.py`](muti-agents/agents/proxy_agent.py))
   - Backend:
     - OpenAI (`PROXY_LLM_BACKEND=openai`, model from `OPENAI_MODEL_NAME`)
     - or Ollama (`PROXY_LLM_BACKEND=ollama`, default `llama3`)
   - Role: choose next action + params from available graph nodes

### Action-node API mapping (33 nodes)

Reference implementation:
- [`muti-agents/agents/action_agents.py`](muti-agents/agents/action_agents.py)
- OpenAPI schema:
  - [`api/openapi-schema.yaml`](api/openapi-schema.yaml)

| Node | Type | API behavior |
|---|---|---|
| `check_balance` | user action | `POST /auth/login/`, `GET /accounts/{id}/` |
| `transfer_funds` | user action | `POST /auth/login/`, `GET /accounts/{id}/`, `POST /transfers/create/`, `GET /accounts/{id}/` |
| `account_detail` | user action | currently mock response |
| `account_list` | user action | currently mock response |
| `pay_bill` | user action | `POST /auth/login/`, `GET /accounts/{id}/`, `POST /deposits/create/`, `GET /accounts/{id}/` |
| `debit_card_transactions` | user action | currently mock response |
| `deposit_creation` | user action | currently mock response |
| `deposit_list` | user action | `GET /deposits/` |
| `transaction_history` | user action | delegates to `get_transactions` |
| `transaction_detail` | user action | `GET /transactions/`, `GET /transactions/{identifier}/` |
| `notification_list` | user action | `GET /notifications/` |
| `notification_detail` | user action | `GET /notifications/{id}/` |
| `user_login` | session action | `POST /auth/login/` |
| `user_logout` | session action | `POST /auth/login/`, `GET /auth/logout/` |
| `get_transactions` | user action | `GET /transactions/` |
| `get_account_details` | user action | `GET /accounts/{id}/` |
| `create_deposit` | user action | `POST /deposits/create/` |
| `get_user_profile` | user action | `GET /auth/verify/` |
| `update_user_profile` | user action | `PUT /auth/update/` |
| `get_debit_cards` | user action | `GET /debit-cards/` |
| `create_debit_card` | user action | currently calls `GET /admin/debit-cards/` |
| `get_debit_card_details` | user action | `GET /admin/debit-cards/`, `GET /admin/debit-cards/{id}/` |
| `get_notifications` | user action | delegates to `notification_list` |
| `admin_list_users` | admin action | intended `GET /admin/users/` |
| `admin_get_user` | admin action | `GET /admin/users/{id}/` |
| `admin_list_accounts` | admin action | `GET /admin/accounts/` |
| `admin_get_account` | admin action | `GET /admin/accounts/{id}/` |
| `admin_list_debit_cards` | admin action | `GET /admin/debit-cards/` |
| `admin_get_debit_card` | admin action | `GET /admin/debit-cards/{id}/` |
| `admin_list_notifications` | admin action | `GET /admin/notifications/` |
| `admin_get_notification` | admin action | `GET /admin/notifications/{id}/` |
| `admin_list_transactions` | admin action | `GET /admin/transactions/` |
| `admin_get_transaction` | admin action | `GET /admin/transactions/{id}/` |

## 7) Dataset Construction from Network Inspection

Capture points:

1. `api-proxy` traffic: `api-tcpdump` sidecar
2. `client-proxy` traffic: `client-tcpdump` sidecar

Primary artifacts:

| Artifact | Producer | Level |
|---|---|---|
| `captures/api-traffic.pcap` | `api-tcpdump` | raw packets |
| `captures/client-traffic.pcap` | `client-tcpdump` | raw packets |
| `captures/tls-keys.log` | proxy capture image (`libsslkeylog`) | TLS decryption keys |
| `captures/api-http-frames.csv` | `scripts/csv_processor.sh` | frame-level features |
| `captures/client-http-frames.csv` | `scripts/csv_processor.sh` | frame-level features |
| `captures/api-http-data.json` | `scripts/pcap_http_extractor.py` | request/response pairs |
| `captures/client-http-data.json` | `scripts/pcap_http_extractor.py` | request/response pairs |
| `*.state` files | processors | incremental frame checkpointing |

TLS note:

- Key logging is implemented via `LD_PRELOAD` + `libsslkeylog.so` in [`proxy/Dockerfile.capture`](proxy/Dockerfile.capture).
- If keys are missing in a given environment, decryption-dependent extraction will be limited (see [`proxy/README-TLS-KEYS.md`](proxy/README-TLS-KEYS.md)).

```mermaid
sequenceDiagram
    participant Persona as Persona Runner
    participant Envoy as Envoy
    participant Proxy as API NGINX Proxy
    participant API as Virtual Bank API
    participant PCAP as tcpdump sidecars
    participant ETL as CSV/HTTP extractors

    Persona->>Envoy: HTTP/2 request (persona-bound source IP)
    Envoy->>Proxy: HTTP/2 over TLS (+ X-Persona-Ip)
    Proxy->>API: Forwarded HTTPS request
    PCAP-->>Proxy: Packet capture (api/client pcap)
    ETL->>PCAP: tshark decode (+ tls-keys.log)
```

## 8) Practical Reproduction (High Level)

1. Start Virtual Bank services + proxies + capture sidecars (`docker-compose.yml`).
2. Bootstrap personas/accounts (`muti-agents/bootstrap_accounts.py`).
3. Run persona orchestration (`muti-agents/main.py` via `persona-runner`).
4. Collect/transform captures into CSV/JSON using scripts in `scripts/`.
5. Attach scenario metadata from `captures/*-MIXED/README.md`.

---
