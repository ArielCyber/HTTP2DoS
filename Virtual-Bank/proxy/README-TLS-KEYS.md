# TLS Key Logging with NGINX

## Issue
Standard NGINX does not support the `ssl_key_log_file` directive. This directive is only available in:
- NGINX Plus (commercial version)
- Patched NGINX builds with the ssl_key_log module

## Current Status
TLS key logging is **not available** with the current standard NGINX setup.

## Solutions

### Option 1: Use OpenResty (Recommended)
OpenResty is based on NGINX and may have better TLS key logging support.

### Option 2: Build NGINX with ssl_key_log patch
Build a custom NGINX image with the ssl_key_log patch applied.

### Option 3: Use a sidecar for TLS key logging
Run a separate container that intercepts TLS connections and logs keys.

### Option 4: Accept limitation
Traffic can still be captured with tcpdump, but decryption requires TLS keys from another source.

## Impact
- Traffic capture (pcap files) still works
- Traffic decryption with tshark requires TLS keys
- Scripts expecting `/captures/tls-keys.log` will not find keys

## Workaround
If TLS key logging is critical, consider:
1. Using mitmproxy in a sidecar container just for key logging
2. Using a pre-built NGINX image with the patch
3. Building a custom NGINX image with ssl_key_log support

