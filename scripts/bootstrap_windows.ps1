$ErrorActionPreference = "Stop"

function Invoke-Python {
  param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
  )

  if ($env:PYTHON_BIN) {
    & $env:PYTHON_BIN @Args
    return
  }

  if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.10 @Args
    return
  }

  & python @Args
}

Set-Location (Resolve-Path (Join-Path $PSScriptRoot ".."))

Invoke-Python -c "import sys; assert sys.version_info >= (3, 10), sys.version"
Invoke-Python -m pip install --upgrade pip setuptools wheel
Invoke-Python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
Invoke-Python -m pip install numpy pandas pillow pyyaml scikit-learn scipy tqdm
Invoke-Python -m pip install einops h5py ipdb ml-collections opencv-python timm ultralytics xarray yacs
Invoke-Python -m pip install boxmot cython easydict faiss-cpu gdown prettytable tabulate tensorboard termcolor
Invoke-Python -m pip install mmengine

try {
  Invoke-Python -m pip install mmpose
} catch {
  Write-Warning "mmpose install failed: $($_.Exception.Message)"
}

try {
  Invoke-Python -m pip install mamba-ssm --no-build-isolation
} catch {
  Write-Warning "mamba-ssm install failed: $($_.Exception.Message)"
}

Invoke-Python @("-m", "pip", "install", "-e", ".")

Write-Host "Windows bootstrap complete."
Write-Host "Next:"
Write-Host "py -3.10 -m sociograph_mamba.validate_env --config configs\\social_cad_stgcn_win3080_smoke.yaml --output outputs\\windows_gpu_env_report.json"
