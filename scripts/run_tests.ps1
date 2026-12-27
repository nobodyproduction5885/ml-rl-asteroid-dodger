param(
    [string]$EnvName = "",
    [switch]$Verbose
)

if ($EnvName -ne "") {
    Write-Host "Activating conda environment: $EnvName"
    conda activate $EnvName
}

Write-Host "Running pytest..."
if ($Verbose) {
    python -m pytest -q -vv
} else {
    python -m pytest -q
}
