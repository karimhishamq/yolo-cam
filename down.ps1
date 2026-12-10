# stops everything (the company profile is included so the trainer is removed too); volumes are kept
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
docker compose --profile company down
