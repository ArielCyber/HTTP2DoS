Attack Type: slow_body

Attack Description:
The slow_body attack sends a large request body (default 5MB) in very small chunks (default 1KB) with significant delays (default 1 second) between each chunk. This attack:

1. Establishes multiple HTTP/2 connections to the target endpoint
2. Sends HEADERS frame immediately (so the API route is recorded)
3. Transmits the request body extremely slowly, chunk by chunk, with delays between chunks
4. Holds connections open after completing the body transmission
5. Ties up server resources (connection pools, request buffers, worker threads) for extended periods

This attack is particularly effective against PUT/POST endpoints that process request bodies, as the server must keep connections and buffers open while waiting for the slow data transmission to complete. The server cannot process other requests while these slow connections consume available worker connections.

Attacker IP Address:
172.21.0.99

Target Resource:
POST /deposits/create