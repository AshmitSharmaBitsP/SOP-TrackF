# SOP Track F: MobileCLIP-S0, reproduced and compressed

SOP trial task, Track F (multimodal and on-device AI), BITS Pilani.

## Goal

Reproduce one baseline from a recent paper, then report one result after compression.

- **Paper:** Vasu et al., *MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced
  Training*, CVPR 2024 ([arXiv 2311.17049](https://arxiv.org/abs/2311.17049)), code
  [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip).
- **Model:** MobileCLIP-S0, the smallest variant (53.8 M parameters).
- **Baseline:** zero-shot retrieval on the Flickr30k test set (1,000 images, 5,000 captions);
  the paper reports image-to-text Recall@1 85.9 and Recall@5 97.1 (Table 20).
- **Compression:** PyTorch post-training dynamic INT8 quantization of all `nn.Linear` layers.

## Results

| CPU, 1,000 images, seed 43 | FP32 | INT8 dynamic | Paper (FP32) |
|---|---|---|---|
| Image to text R@1 | 85.7 | 74.7 | 85.9 |
| Image to text R@5 | 97.1 | 93.0 | 97.1 |
| Size of weights | 215.4 MB | 171.4 MB (20.4 % smaller) | |
| Image / text encoder latency, batch 1 | 48.2 / 18.0 ms | 55.8 / 16.1 ms (within noise) | |

- The FP32 baseline reproduces the paper within 0.2 points on all six recall numbers.
- Dynamic INT8 reaches only 27 % of the weights (the Linear layers) and costs 11 points of R@1.
- A diagnostic shows the whole drop comes from the text encoder; the image encoder can be
  quantized this way with no loss.

Full table: [`results/comparison_fp32_vs_int8.md`](results/comparison_fp32_vs_int8.md).
Analysis and limitations: [`NOTES.md`](NOTES.md).

## Seed

**43**, the last two digits of my ID number (2023A7PS0643P). It is set once, as `SEED` in
[`scripts/config.py`](scripts/config.py), and used for every random choice: the random subset
when `NUM_IMAGES` is set, and the image and caption used for timing.

## Hardware and software

Windows 11, Intel Core Ultra 9 185H (8 threads used), 64 GB RAM, NVIDIA RTX 3000 Ada
Generation Laptop GPU (8 GB). Python 3.14.6, torch 2.14.1 (CUDA 13.0 build), Apple's
`mobileclip` package at commit `48faa0f`. Exact versions: [`requirements.txt`](requirements.txt).

INT8 numbers are CPU numbers: PyTorch's dynamic quantization has no GPU version.

## Folder structure

```
scripts/
  config.py          every setting, in one place (seed, number of images, timing, dtype)
  common.py          shared code: data loading, Recall@K, latency timing, model size
  check_setup.py     step 1: checks that the model loads and runs on the GPU
  prepare_data.py    step 2: downloads and checks the Flickr30k test set
  baseline.py        step 3: evaluates FP32 MobileCLIP-S0 on GPU and CPU
  quantize.py        step 4: dynamic INT8 quantization, same evaluation on CPU
  diagnose_quant.py  step 4: which part of the model causes the accuracy drop
  compare.py         step 5: before/after comparison table
  run_all.py         baseline -> quantize -> compare, in one command
results/             raw outputs of every run (logs, metrics, timings, predictions)
checkpoints/         model weights (not in Git; see setup)
data/                Flickr30k test set (not in Git; see setup)
COMMANDS.md          every command that was run, in order
STUCK_LOG.md         every problem hit, and how it was fixed
NOTES.md             working notes: dataset choice, results, analysis, limitations
AI_USE.md            disclosure of AI tool use
```

## Setup

From the repository root, in PowerShell:
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force checkpoints
curl.exe -fL -o checkpoints\mobileclip_s0.pt https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_s0.pt
.\.venv\Scripts\python.exe scripts\check_setup.py
.\.venv\Scripts\python.exe scripts\prepare_data.py
```
`check_setup.py` should end with `SETUP OK`, and `prepare_data.py` with `DATA OK`.
If the project folder is moved, always call `.\.venv\Scripts\python.exe` (never `pip.exe`).

## Running the experiment

```powershell
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe scripts\baseline.py      # FP32, GPU and CPU   -> results/baseline/
.\.venv\Scripts\python.exe scripts\quantize.py      # INT8, CPU           -> results/quant_int8_dynamic/
.\.venv\Scripts\python.exe scripts\compare.py       # comparison table    -> results/comparison_fp32_vs_int8.md
```
or all three in one go:
```powershell
.\.venv\Scripts\python.exe scripts\run_all.py
```
The full run takes about 6 minutes (the CPU evaluation is the slow part).
`scripts\diagnose_quant.py` (about 10 minutes) repeats the diagnosis of the accuracy drop.

## Live rerun: change one value, run one command

1. Open [`scripts/config.py`](scripts/config.py) in an editor and change **one** value, for example
   `NUM_IMAGES = 200` (evaluate on a random subset of 200 images, chosen with seed 43).
2. Run:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_all.py
   ```

With `NUM_IMAGES = 200` this took about 4.5 minutes. For a faster demo, also set
`TIMED_RUNS = 30`. Subset runs write to folders ending in `_n200`, so the full results are
never overwritten. Recall on a subset is higher than on all 1,000 images (fewer captions to
choose from) and is not comparable with the paper. Set `NUM_IMAGES = None` again afterwards.

The other bit width this method offers, `QUANT_DTYPE = "float16"`, does **not** work on this
laptop: PyTorch's only quantization engine here (`onednn`) has no FP16 dynamic Linear layer
(error saved in `results/quant_float16_dynamic_n200/run.log`). INT8 is the only bit width that
runs here.

A rehearsal of this with `NUM_IMAGES = 200` is saved in `results/baseline_n200/`,
`results/quant_int8_dynamic_n200/` and `results/comparison_fp32_vs_int8_n200.md`.
