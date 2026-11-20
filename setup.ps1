$ErrorActionPreference = 'Stop'

$environmentPath = Join-Path $PSScriptRoot '.venv'
$environmentPython = Join-Path $environmentPath 'Scripts\python.exe'
$requirementsPath = Join-Path $PSScriptRoot 'requirements.txt'

if (-not (Test-Path -LiteralPath $environmentPython -PathType Leaf)) {
    python -m venv $environmentPath
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not create the project virtual environment.'
    }
}

& $environmentPython -c "import pip" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $environmentPython -m ensurepip
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not install pip in the project virtual environment.'
    }
}

& $environmentPython -m pip install -r $requirementsPath
if ($LASTEXITCODE -ne 0) {
    throw 'Dependency installation failed.'
}
