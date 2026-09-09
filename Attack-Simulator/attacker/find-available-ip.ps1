# Script to find available IP addresses in sim_net network

Write-Host "Checking sim_net network configuration..." -ForegroundColor Cyan

$networkInfo = docker network inspect sim_net | ConvertFrom-Json

if ($networkInfo) {
    $subnet = $networkInfo.IPAM.Config[0].Subnet
    $gateway = $networkInfo.IPAM.Config[0].Gateway
    
    Write-Host "`nNetwork: sim_net" -ForegroundColor Green
    Write-Host "Subnet: $subnet" -ForegroundColor Green
    Write-Host "Gateway: $gateway" -ForegroundColor Green
    
    # Extract subnet range
    if ($subnet -match "(\d+\.\d+\.\d+)\.(\d+)/(\d+)") {
        $baseIP = $matches[1]
        $startOctet = [int]$matches[2]
        $prefix = [int]$matches[3]
        
        # Calculate available IPs (for /24, that's 1-254, excluding gateway)
        $usedIPs = @()
        foreach ($container in $networkInfo.Containers.PSObject.Properties) {
            $ip = $container.Value.IPv4Address
            if ($ip -match "(\d+\.\d+\.\d+\.\d+)") {
                $usedIPs += $matches[1]
            }
        }
        
        Write-Host "`nCurrently used IPs:" -ForegroundColor Yellow
        $usedIPs | Sort-Object | ForEach-Object { Write-Host "  $_" }
        
        Write-Host "`nRecommended available IPs for attacker:" -ForegroundColor Green
        $recommended = @("172.21.0.100", "172.21.0.200", "172.21.0.150", "172.21.0.250")
        foreach ($ip in $recommended) {
            if ($usedIPs -notcontains $ip) {
                Write-Host "  $ip" -ForegroundColor Cyan
            }
        }
        
        Write-Host "`nTo use a specific IP, update docker-run.ps1 with:" -ForegroundColor Yellow
        Write-Host '  $SOURCE_IP = "172.21.0.100"' -ForegroundColor White
    }
} else {
    Write-Host "Error: Could not inspect sim_net network" -ForegroundColor Red
    Write-Host "Make sure the network exists: docker network ls" -ForegroundColor Yellow
}

