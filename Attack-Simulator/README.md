# HTTP/2 Low & Slow Attack Lab

This project simulates HTTP/2 "Low and Slow" Denial of Service (DoS) attacks against an Nginx server proxying to a Python backend. It demonstrates how HTTP/2 specific features (and misconfigurations) can be exploited to exhaust server resources.

## Attack Modes

The simulator (`attacker/http2_client.py`) supports several modes. Below are the commands to run each attack.

### 1. Slow Body Attack (Slow POST)
Sends the request body in tiny chunks with a delay between them. This keeps the connection open for a very long time, exhausting Nginx worker connections.

**Command:**
```bash
python attacker/http2_client.py --mode slow_body --method POST --path /api/upload --conns 300 --streams 1 --delay 1
```

**Parameters:**
*   `--mode slow_body`: Selects the slow body attack logic.
*   `--method POST`: Required for sending a body.
*   `--path /api/upload`: The endpoint that accepts uploads.
*   `--conns 300`: Number of concurrent TCP connections. (Targeting > Nginx `worker_connections`).
*   `--streams 1`: Number of HTTP/2 streams per connection.
*   `--delay 1`: Delay (in seconds) between sending chunks.
*   `--chunk_size 1024`: (Default) Size of each chunk in bytes. Small chunks + delay = slow rate.

### 2. Delayed Finish Attack
Sends almost the entire request body but holds back the final byte(s). The server waits indefinitely for the request to complete, tying up resources.

**Command:**
```bash
python attacker/http2_client.py --mode delayed_finish --method POST --path /api/upload --conns 300 --streams 1
```

**Parameters:**
*   `--mode delayed_finish`: Sends body - 1 chunk, then waits.
*   `--conns 300`: Number of connections to saturate the server.

### 3. Idle Stream Attack
Opens TCP connections and performs the HTTP/2 handshake (SETTINGS, etc.) but sends no requests. Or opens a stream and does nothing.

**Command:**
```bash
python attacker/http2_client.py --mode idle_stream --conns 300
```

**Parameters:**
*   `--mode idle_stream`: Just holds the connection open.
*   Note: Nginx might close these faster due to `client_header_timeout` if no headers are sent, or `keepalive_timeout` if idle.

### 4. Normal Mode (Verification)
Sends a standard, fast request to verify the server is reachable or to check latency.

**Command:**
```bash
python attacker/http2_client.py --mode normal --method GET --path /api/data --conns 1
```

## Monitoring & Logs

### Nginx Status
Access the Nginx status page to see active connections:
```bash
curl -k https://localhost:8443/nginx_status
```

### Attacker Logs
The attacker script logs real-time statistics to the console:
*   **Active**: Currently open connections.
*   **Est (Established)**: Total successful connections made.
*   **Closed**: Connections closed gracefully or by the server.
*   **Failed**: Connections that failed to establish (e.g., connection refused, timeout).

If `Active` drops while `Closed/Failed` rises, the server is shedding the load.

## Environment Setup

**Start the Lab:**
```bash
cd ws/http2-slow-attack-lab
docker compose up --build -d
```

**Restart Nginx (to apply config changes):**
```bash
docker restart h2_nginx
```

**Restart Backend:**
```bash
docker restart slow_app
```

