# Exact commands, in the order they were run

Machine: Windows 11 Pro, Intel Core Ultra 9 185H, 64 GB RAM,
NVIDIA RTX 3000 Ada Generation Laptop GPU (8 GB), driver 595.95.
Shell: PowerShell. Every command after step 1 is run from the repository root.

## Step 1: Setup (27 Nov 2026)

Inspect the hardware:
```powershell
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py -0p
```

Check that PyTorch has a CUDA build for Python 3.14 (it does: 2.14.1+cu130):
```powershell
py -3.14 -m pip index versions torch --index-url https://download.pytorch.org/whl/cu130
```

Clone the repository:
```powershell
git clone https://github.com/AshmitSharmaBitsP/SOP-TrackF.git D:\Users\Ashmit.Sharma\SOP-TrackF
cd D:\Users\Ashmit.Sharma\SOP-TrackF
```

Create the virtual environment and install PyTorch with CUDA 13.0 (about 3 GB, took over 10 minutes):
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130
```

Install Apple's MobileCLIP package, pinned to one commit of github.com/apple/ml-mobileclip:
```powershell
.\.venv\Scripts\python.exe -m pip install "git+https://github.com/apple/ml-mobileclip.git@48faa0fea4b08d74188b3841771aca6ff2c92852"
```

Download the MobileCLIP-S0 weights (link from Apple's `get_pretrained_models.sh`) and fingerprint them:
```powershell
New-Item -ItemType Directory -Force checkpoints
curl.exe -fL -o checkpoints\mobileclip_s0.pt https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_s0.pt
Get-FileHash checkpoints\mobileclip_s0.pt -Algorithm SHA256
```
Result: 205.93 MB, SHA256 `809B408EFF74F8058843E86A1F92967097D42BA782450E85B8F4867B7F0CA0B7`.

Check that the model loads and runs on the GPU, saving the output:
```powershell
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe scripts\check_setup.py 2>&1 | ForEach-Object { "$_" } | Out-File -Encoding utf8 results\setup_check.log
```

Record exact package versions (the header lines of `requirements.txt` were then added by hand):
```powershell
.\.venv\Scripts\python.exe -m pip freeze
```

To rebuild this environment on another machine:
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
