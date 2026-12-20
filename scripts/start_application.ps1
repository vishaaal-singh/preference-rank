param([int]$ApiPort = 8000, [int]$UiPort = 7860)
$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Project
$env:PYTHONPATH = "$Project/models/application/python-deps;$Project/models/deployment/python-deps"
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& "$Project/.venv-transformer/Scripts/python.exe" -B -m src.application.launch --api-port $ApiPort --ui-port $UiPort
exit $LASTEXITCODE
