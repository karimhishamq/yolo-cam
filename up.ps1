# .\up.ps1            customer setup: detector only          -> http://localhost:<DETECT_PORT>/detect/
# .\up.ps1 -Company   company setup: trainer + update server + a test detector (keys for the update server are
#                     generated into .env on first run and kept; the test detector uses http://update-server:8900)
# Detector software signing keys are NOT generated here: a person creates the private key once with
# tools/gen_signing_key.py and keeps it; put the printed public key into .env as DETECTOR_SOFTWARE_PUBKEY.
param([switch]$Company)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Get-FreePort { $l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0); $l.Start(); $p = $l.LocalEndpoint.Port; $l.Stop(); return $p }
function New-Key { $b = New-Object byte[] 24; [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); return (($b | ForEach-Object { $_.ToString('x2') }) -join '') }
# keep other settings in .env (e.g. DETECTOR_ALLOW_IMPORT, TORCH_THREADS, update keys); rewrite only the ports
# (empty update settings are dropped so they can be filled in below)
$lines = @()
if (Test-Path .env) { $lines = @(Get-Content .env | Where-Object { $_ -notmatch '^(PORT|DETECT_PORT|TRAIN_PORT|UPDATE_PORT)=' -and $_ -notmatch '^(UPDATE_PUBLISH_KEY|UPDATE_CLIENT_KEY|UPDATE_CLIENT_KEYS|UPDATE_SERVER_URL)=$' }) }
function Get-EnvValue($name) { $v = $null; foreach ($l in $lines) { if ($l -match "^$name=(.*)$") { $v = $Matches[1] } }; return $v }
$dport = Get-FreePort
$lines += "DETECT_PORT=$dport"
$services = @('yolo-cam-detector')
$profileArgs = @()
if ($Company) {
  $tport = Get-FreePort
  $uport = Get-FreePort
  $lines += "TRAIN_PORT=$tport"
  $lines += "UPDATE_PORT=$uport"
  # update server keys: generated once, then kept (customers' keys must not change on every start)
  if (-not (Get-EnvValue 'UPDATE_PUBLISH_KEY')) { $lines += "UPDATE_PUBLISH_KEY=$(New-Key)" }
  $ck = Get-EnvValue 'UPDATE_CLIENT_KEY'
  if (-not $ck) { $ck = New-Key; $lines += "UPDATE_CLIENT_KEY=$ck" }
  $cks = Get-EnvValue 'UPDATE_CLIENT_KEYS'
  if (-not $cks) { $lines += "UPDATE_CLIENT_KEYS=company-test:$ck" }
  elseif (-not (",$cks,".Contains(":$ck,"))) { Write-Warning 'UPDATE_CLIENT_KEY is not listed in UPDATE_CLIENT_KEYS - the test detector will be refused' }
  if (-not (Get-EnvValue 'UPDATE_SERVER_URL')) { $lines += 'UPDATE_SERVER_URL=http://update-server:8900' }
  $services += 'yolo-cam-trainer', 'yolo-cam-update-server'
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
if ($Company) {
  Write-Host "Train:   http://localhost:$tport/train/"
  Write-Host "Updates: http://localhost:$uport/api/updates/health  (API only; keys in .env)"
}
