#!/bin/bash
# Script to find available IP addresses in sim_net network

echo "Checking sim_net network configuration..."

NETWORK_INFO=$(docker network inspect sim_net 2>/dev/null)

if [ $? -eq 0 ]; then
    SUBNET=$(echo "$NETWORK_INFO" | grep -oP '"Subnet": "\K[^"]+')
    GATEWAY=$(echo "$NETWORK_INFO" | grep -oP '"Gateway": "\K[^"]+')
    
    echo ""
    echo "Network: sim_net"
    echo "Subnet: $SUBNET"
    echo "Gateway: $GATEWAY"
    echo ""
    echo "Currently used IPs:"
    echo "$NETWORK_INFO" | grep -oP '"IPv4Address": "\K[^"]+' | sed 's|/.*||' | sort
    
    echo ""
    echo "Recommended available IPs for attacker:"
    echo "  172.21.0.100"
    echo "  172.21.0.200"
    echo "  172.21.0.150"
    echo "  172.21.0.250"
    echo ""
    echo "To use a specific IP, update docker-run.sh with:"
    echo '  SOURCE_IP="172.21.0.100"'
else
    echo "Error: Could not inspect sim_net network"
    echo "Make sure the network exists: docker network ls"
fi

