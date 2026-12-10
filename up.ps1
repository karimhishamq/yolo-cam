# .\up.ps1            customer setup: detector only          -> http://localhost:<DETECT_PORT>/detect/
# .\up.ps1 -Company   company setup: trainer + detector
param([switch]$Company)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Get-FreePort { $l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0); $l.Start(); $p = $l.LocalEndpoint.Port; $l.Stop(); return $p }
# keep other settings in .env (e.g. DETECTOR_ALLOW_IMPORT, TORCH_THREADS); rewrite only the ports
$lines = @()
if (Test-Path .env) { $lines = @(Get-Content .env | Where-Object { $_ -notmatch '^(PORT|DETECT_PORT|TRAIN_PORT)=' }) }
$dport = Get-FreePort
$lines += "DETECT_PORT=$dport"
$services = @('yolo-cam-detector')
$profileArgs = @()
if ($Company) {
  $tport = Get-FreePort
  $lines += "TRAIN_PORT=$tport"
  $services += 'yolo-cam-trainer'
  $profileArgs = @('--profile', 'company')
}
Set-Content -Path .env -Value $lines -Encoding ascii
docker compose @profileArgs up -d --build
if ($LASTEXITCODE -ne 0) { throw 'docker compose up failed' }
$ok = $false
for ($i = 0; $i -lt 120; $i++) {
  $ok = $true
  foreach ($s in $services) { if ((docker inspect -f '{{.State.Health.Status}}' $s 2>$null) -ne 'healthy') { $ok = $false } }
  if ($ok) { break }
  Start-Sleep -Seconds 2
}
if (-not $ok) { throw "Services not healthy: $($services -join ', ')" }
Write-Host "Detect:  http://localhost:$dport/detect/"
if ($Company) { Write-Host "Train:   http://localhost:$tport/train/" }
