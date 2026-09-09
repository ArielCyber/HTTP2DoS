Attack Type: delayed_finish

Attack Description:
The delayed_finish attack is a low/slow DoS technique that sends almost the entire request body quickly, but deliberately withholds the final bytes (default: last 1KB). This attack:

1. Establishes many concurrent HTTP/2 connections (default: 600)
2. Sends HEADERS frame immediately (so the API route is recorded)
3. Transmits most of the request body (e.g., ~4.999MB of a 5MB body) in fast 16KB chunks
4. Intentionally never sends the final chunk, keeping the stream incomplete
5. Holds connections open indefinitely while the server waits for request completion

This is a low/slow attack because it uses low bandwidth (only connection overhead after initial burst) but keeps connections open for extended periods (slow resource release). The server cannot process other requests while these incomplete connections consume available worker connections, memory buffers, and connection pool slots. The attack exhausts server resources through connection starvation rather than bandwidth saturation.

Attacker IP Address:
172.21.0.100

Target Resource:
POST /auth/login