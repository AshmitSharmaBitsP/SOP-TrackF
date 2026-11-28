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

Clone the repository (first into my user folder; moved on 28 Nov, see below):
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

## Moving the project to D:\SOP proj (28 Nov 2026)

Copied the whole project (Git history, `.venv`, weights) to a new folder, checked it, then
deleted the old copy. The path contains a space, so it is always quoted.
```powershell
robocopy "D:\Users\Ashmit.Sharma\SOP-TrackF" "D:\SOP proj\SOP-TrackF" /E /COPY:DAT /R:1 /W:1
```
Result: 3.919 GB, 43,181 files, 0 failed (robocopy exit code 1 = copied successfully).

Checks run in the new folder: `git log --oneline` (same 6 commits), `git status` (clean), the same
file count and byte total as the old folder, the same SHA256 for the weights, and the setup check:
```powershell
cd "D:\SOP proj\SOP-TrackF"
.\.venv\Scripts\python.exe scripts\check_setup.py
```
Output matched `results/setup_check.log` (CUDA True, 53.8 M parameters, SETUP OK).
Then the old copy was deleted:
```powershell
Remove-Item -LiteralPath D:\Users\Ashmit.Sharma\SOP-TrackF -Recurse -Force
```

From here on, every command is run from `D:\SOP proj\SOP-TrackF`.

## Step 2: Evaluation data (28 Nov 2026)

Download the Flickr30k test split (`clip-benchmark/wds_flickr30k`, 1,000 images, 139 MB) into
`data/flickr30k` and save a description of it. Progress bars are turned off so the log stays
readable, and PowerShell's `RemoteException` wrapper lines are filtered out:
```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_DISABLE_PROGRESS_BARS='1'
.\.venv\Scripts\python.exe scripts\prepare_data.py 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -ne 'System.Management.Automation.RemoteException' } | Out-File -Encoding utf8 results\data_check.log
```
Result: 1000 images, 5000 captions (5 per image), DATA OK.

## Rebuilding the environment

To rebuild this environment on another machine:
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
