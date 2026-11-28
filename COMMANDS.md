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
Result: 215.9 MB (205.93 MiB; the first version of this file wrote "205.93 MB" by mistake), SHA256 `809B408EFF74F8058843E86A1F92967097D42BA782450E85B8F4867B7F0CA0B7`.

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

## Step 3: FP32 baseline (28 Nov 2026)

All settings are in `scripts/config.py` (seed 43). The script writes its own `run.log`, so the
console output does not need to be redirected. `PYTHONWARNINGS` hides a harmless
FutureWarning from the `timm` library inside Apple's code.

First run, with PyTorch's default GPU settings (TF32 allowed for convolutions). This was run
before `GPU_ALLOW_TF32` existed in the config; the folder was renamed afterwards:
```powershell
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONWARNINGS='ignore::FutureWarning'
.\.venv\Scripts\python.exe scripts\baseline.py
Rename-Item results\baseline baseline_tf32_default
```

Diagnostic for the GPU/CPU difference: compare embeddings of 64 images and 64 captions with
TF32 on and off (a short Python snippet run from Git Bash; output in
`results/baseline/tf32_check.log`). Result: 6.05e-04 with TF32 on, 1.35e-06 with it off.

Final baseline, true FP32 on the GPU (`GPU_ALLOW_TF32 = False` in `scripts/config.py`):
```powershell
.\.venv\Scripts\python.exe scripts\baseline.py
```
Result: image-to-text R@1 85.7, R@5 97.1 (paper 85.9, 97.1). Outputs in `results/baseline/`.

## Step 4: Dynamic INT8 quantization (28 Nov 2026)

Count parameters by layer type, to see what dynamic quantization can reach (a short Python
snippet run from Git Bash; output in `results/layer_inventory.log`). Result: nn.Linear holds
14.7 M of 53.8 M parameters (27 %).

Quantize every nn.Linear layer to INT8 and evaluate on the CPU (`QUANT_DTYPE = "int8"` in
`scripts/config.py`). From here on `PYTHONWARNINGS` is not needed: `common.py` filters the
timm warning and saves all other warnings into `run.log`.
```powershell
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe scripts\quantize.py
```
Result: image-to-text R@1 74.7 (FP32: 85.7), size 171.4 MB (FP32: 215.4 MB).
Outputs in `results/quant_int8_dynamic/`.

Diagnose where the accuracy drop comes from (about 10 minutes on the CPU):
```powershell
.\.venv\Scripts\python.exe scripts\diagnose_quant.py
```
Result: quantizing only the text encoder gives R@1 74.4; only the image encoder gives 85.8.
Outputs: `results/quant_int8_dynamic/diagnosis.log` and `diagnosis.json`.

## Step 5: Before/after comparison (28 Nov 2026)

Compare the saved FP32 and INT8 results (CPU against CPU; no model is run):
```powershell
.\.venv\Scripts\python.exe scripts\compare.py
```
Outputs: `results/comparison_fp32_vs_int8.md` and `.json`.

## Step 7: Live-rerun rehearsal (28 Nov 2026)

Changed one value in `scripts/config.py` (`NUM_IMAGES = None` -> `NUM_IMAGES = 200`), ran the
whole experiment with one command, then set it back to `None`:
```powershell
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe scripts\run_all.py
git status --short
```
Took 263 s. `git status` showed only new `_n200` folders: the full results were not modified.
Outputs: `results/baseline_n200/`, `results/quant_int8_dynamic_n200/`,
`results/comparison_fp32_vs_int8_n200.md`.

## Rebuilding the environment

To rebuild this environment on another machine:
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
