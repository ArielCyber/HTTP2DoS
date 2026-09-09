#!/bin/sh
# Wrapper script to enable OpenSSL SSLKEYLOGFILE for NGINX
# This uses LD_PRELOAD to hook into OpenSSL and log TLS keys

set -e

# Ensure key log file exists and is writable
touch "$SSLKEYLOGFILE" && chmod 666 "$SSLKEYLOGFILE"

# Check if we can use sslkeylog library (if available)
if command -v sslkeylog >/dev/null 2>&1; then
    # Use sslkeylog if available
    exec sslkeylog "$SSLKEYLOGFILE" nginx -g "daemon off;"
else
    # Fallback: Try using LD_PRELOAD with a compatible library
    # Note: Standard NGINX doesn't support SSLKEYLOGFILE directly
    # This is a limitation - TLS key logging requires patched NGINX or alternative tools
    echo "Warning: SSLKEYLOGFILE not directly supported by standard NGINX"
    echo "TLS keys will not be logged. Consider using a patched NGINX build."
    exec nginx -g "daemon off;"
fi

