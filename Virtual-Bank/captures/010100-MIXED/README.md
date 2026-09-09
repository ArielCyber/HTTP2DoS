Attack Type: idle_stream

Attack Description:
The idle_stream attack is a low/slow DoS technique that exploits HTTP/2's multiplexing capability to exhaust server resources with minimal bandwidth usage. This attack:

1. Establishes many concurrent HTTP/2 connections (typically 200-250 connections to saturate server connection limits)
2. Opens multiple streams per connection (typically 15-20 streams per connection, leveraging HTTP/2 multiplexing)
3. Sends HEADERS frames announcing requests with large content-length values (e.g., 5MB) for POST/PUT/PATCH methods
4. Intentionally never sends any DATA frames, leaving streams in an idle state
5. Holds connections open indefinitely while the server waits for the promised request body data

This is a low/slow attack because it uses extremely low bandwidth (only HEADERS frames, typically a few hundred bytes per stream) but keeps connections and streams open for extended periods (slow resource release). The server allocates memory buffers, stream state tracking, and worker threads expecting data that never arrives. With HTTP/2 multiplexing, a single connection can hold many idle streams, multiplying the resource consumption. For example, 240 connections with 20 streams each creates 4,800 idle streams, each potentially allocating 5MB buffers, resulting in significant memory waste and connection pool exhaustion. Legitimate users are denied service as the server's connection limit is saturated and resources are tied up waiting for data that will never be sent.

Attacker IP Address:
172.21.0.98

Target Resource:
POST /auth/login