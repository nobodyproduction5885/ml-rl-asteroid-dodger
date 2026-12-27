<#
  PowerShell script to create a conda environment and install CPU or GPU PyTorch.
  Usage (PowerShell):
    .\scripts\setup_conda_env.ps1 -EnvName asteroid-dodger -UseGPU $true
#>

param(
    [string]$EnvName = "asteroid-dodger",
    [switch]$UseGPU
)

Write-Host "Creating conda environment '$EnvName' from environment.yml..."
conda env create -f environment.yml -n $EnvName

Write-Host "Activating environment..."
conda activate $EnvName

if ($UseGPU) {
    Write-Host "Attempting GPU install of PyTorch (CUDA 11.8). If this fails, rerun with -UseGPU:$false to install CPU-only version." -ForegroundColor Yellow
    # This uses the official PyTorch channel for Windows with CUDA 11.8
    pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
} else {
    Write-Host "Installing CPU-only PyTorch." -ForegroundColor Yellow
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
}

Write-Host "Installing Python requirements from requirements.txt..."
pip install -r requirements.txt

Write-Host "Done. Activate with: conda activate $EnvName"
