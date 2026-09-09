#!/bin/bash
# Helper script to run the attacker container

NETWORK="sim_net"
# Source IP must be in the sim_net subnet (172.21.0.0/24)
# Use an IP that's not already assigned (check with: docker network inspect sim_net)
# Recommended: Use 172.21.0.100 or higher to avoid conflicts
SOURCE_IP="172.21.0.99"
IMAGE="http2-attacker"

# Default parameters
MODE="${1:-slow_body}"
# Use Docker service name or IP. api-proxy is the service name in Virtual-Bank docker-compose
# Port 443 is the container port (444 is the host mapping)
TARGET_HOST="${2:-api-proxy}"
PORT="${3:-443}"
CONNS="${4:-600}"
TARGET_PATH="${5:-/auth/login}" 
METHOD="${6:-POST}"

echo "Running HTTP/2 attack simulator..."
echo "Mode: $MODE"
echo "Method: $METHOD"
echo "Target: $TARGET_HOST:$PORT$TARGET_PATH"
echo "Connections: $CONNS"
echo "Source IP: $SOURCE_IP"

docker run --rm \
  --network "$NETWORK" \
  --ip "$SOURCE_IP" \
  "$IMAGE" python /app/http2_client.py \
  --host "$TARGET_HOST" \
  --port "$PORT" \
  --path "$TARGET_PATH" \
  --method "$METHOD" \
  --mode "$MODE" \
  --conns "$CONNS" \
  --streams 1 \
  --source_ip "$SOURCE_IP" \
  "${@:7}"

