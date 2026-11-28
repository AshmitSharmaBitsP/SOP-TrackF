# Working notes

Notes kept while doing the work. They are not the report: the two-page report is written
separately, in my own words.

## Step 2: Choice of evaluation set (28 Nov 2026)

**Chosen:** Flickr30k test split, 1,000 images with 5 captions each (5,000 captions),
from the Hugging Face dataset `clip-benchmark/wds_flickr30k`.

**Headline metric:** image-to-text retrieval Recall@1 and Recall@5. Text-to-image is
reported too, because it comes out of the same computation.

**Target numbers from the paper** (Vasu et al., MobileCLIP, CVPR 2024, arXiv 2311.17049 v2,
Table 20 "Extended zero-shot evaluations", MobileCLIP-S0 row):

| Direction | R@1 | R@5 | R@10 |
|---|---|---|---|
| Image to text | 85.9 | 97.1 | 98.8 |
| Text to image | 67.7 | 88.8 | 93.3 |

(Table 7 gives the same R@1 values. These were read from the arXiv HTML version and still
need to be checked against the PDF by me before I cite them in the report.)

**Why this set:**
- The paper reports it for S0, with R@1, R@5 and R@10, so there is a real number to compare with.
- The paper says it evaluates with the DataComp benchmark, and DataComp's Flickr30k data is
  this exact Hugging Face copy, so the test data is as close to theirs as I can get.
- It is small (139 MB on disk), so a full evaluation takes seconds on the GPU. That makes the
  live rerun practical.

**Alternatives considered:**

| Option | Paper's S0 number | Size | Why not |
|---|---|---|---|
| MS-COCO 5k test | I→T R@1 58.7, R@5 81.1 | 840 MB | Good backup, but 5 times larger and slower |
| ImageNet-1k val | 67.8 % top-1 | 6.8 GB | Too big for a 3 to 5 hour task |
| CIFAR-10 | **not reported for S0 anywhere in the paper** | ~170 MB | Nothing to compare my number against |

**What the data check found** (`results/data_check.log`):
- 1,000 images and 5,000 captions (exactly 5 per image), in 5 `.tar` shards. The SHA256 of
  every shard is recorded, so the exact files can be identified.
- Images are JPEGs of different sizes (194 distinct sizes, most often 500 x 333). The model's
  preprocessing resizes them to 256 x 256, as found in step 1.

**Limitations to remember for the report:**
- 1,000 images is small: one image changes image-to-text R@1 by 0.1 points.
- The paper does not state its retrieval split or exact protocol in the text; I am relying on it
  saying "DataComp evaluation". The match is likely but not proven.
- No randomness is involved in this step. Seed 43 is set in step 3, where it matters (for
  example if we evaluate on a random subset).

## Step 3: FP32 baseline (28 Nov 2026)

**Setup:** MobileCLIP-S0, FP32, re-parameterized for inference (Apple's loader default),
Apple's preprocessing (resize to 256, centre crop 256, no normalization), all 1,000 test
images and 5,000 captions, seed 43, 8 CPU threads, TF32 off on the GPU.
Raw outputs: `results/baseline/`.

**Retrieval on Flickr30k (identical on GPU and CPU):**

| Direction | Metric | Mine | Paper (Table 20) | Gap |
|---|---|---|---|---|
| Image to text | R@1 | 85.7 | 85.9 | -0.2 |
| Image to text | R@5 | 97.1 | 97.1 | 0.0 |
| Image to text | R@10 | 98.7 | 98.8 | -0.1 |
| Text to image | R@1 | 67.6 | 67.7 | -0.1 |
| Text to image | R@5 | 88.7 | 88.8 | -0.1 |
| Text to image | R@10 | 93.4 | 93.3 | +0.1 |

The reproduction matches: every number is within 0.2 points, and for image-to-text one point
is 10 images, so -0.2 means 2 images. Possible reasons for the small gap, none tested: a
slightly different image decoder or resize implementation (PIL/torchvision versions),
different software versions from Apple's, or the paper rounding differently.

**Size:** 53.8 M parameters (11.4 M image, 42.4 M text). 215.4 MB as saved FP32 weights.

**Latency, batch size 1, 100 timed runs after 10 warm-up runs** (`latency_raw.csv` has every run):

| Device | Image encoder | Text encoder |
|---|---|---|
| GPU, RTX 3000 Ada laptop, FP32 (TF32 off) | 17.42 ± 3.63 ms | 7.85 ± 2.22 ms |
| CPU, Core Ultra 9 185H, 8 threads, FP32 | 48.24 ± 3.03 ms | 17.97 ± 1.22 ms |

**Things that surprised me:**
- TF32 was on by default for GPU convolutions, so the first "FP32" run was not pure FP32 (see
  STUCK_LOG entry 11). Turning it off did not change recall but doubled GPU latency (image
  encoder 7.8 -> 17.4 ms). First run kept in `results/baseline_tf32_default/`.
- The paper reports 1.5 ms (image) + 1.6 ms (text) for S0, measured on an iPhone 12 Pro Max
  with Core ML. My numbers are much higher and not comparable: different hardware, a different
  runtime, and batch size 1 on a laptop GPU is dominated by the fixed cost of launching each
  layer rather than by the maths.
- CPU latency moved by about 5% between two runs with nothing changed (46.0 -> 48.2 ms for the
  image encoder). Differences of that size between FP32 and INT8 should not be over-read.
- The text encoder is 79% of the parameters, but the image encoder is the slower one: the image
  encoder processes a 256 x 256 image through convolutions, while the text encoder has only
  4 transformer layers over 77 tokens.

## Step 4: Dynamic INT8 quantization (28 Nov 2026)

**Method:** `torch.ao.quantization.quantize_dynamic` on every `nn.Linear` layer (20 layers),
INT8 weights with one scale per tensor, activations quantized on the fly for every input.
No retraining, no calibration data. Runs on the CPU only (PyTorch has no GPU path for it), so
all INT8 numbers are CPU numbers, compared with the CPU FP32 baseline.

**What it can reach** (`results/layer_inventory.log`):

| Layer type | Parameters | Share | Quantized? |
|---|---|---|---|
| Token embedding (text) | 25.3 M | 47 % | No (dynamic INT8 does not support it) |
| Conv2d (mostly image encoder) | 12.9 M | 24 % | No |
| Linear | 14.7 M (text 12.6 M, image 2.1 M) | 27 % | Yes |

**Results** (`results/quant_int8_dynamic/`, CPU, 1,000 images, seed 43):

| | FP32 | INT8 dynamic | Change |
|---|---|---|---|
| Image to text R@1 / R@5 | 85.7 / 97.1 | 74.7 / 93.0 | -11.0 / -4.1 |
| Text to image R@1 / R@5 | 67.6 / 88.7 | 56.2 / 81.4 | -11.4 / -7.3 |
| Size | 215.4 MB | 171.4 MB | 20.4 % smaller (1.26x) |
| Image encoder latency | 48.24 ± 3.03 ms | 55.76 ± 6.02 ms | slower |
| Text encoder latency | 17.97 ± 1.22 ms | 16.13 ± 3.22 ms | about the same (within noise) |

**Diagnosis of the accuracy drop** (`results/quant_int8_dynamic/diagnosis.log`):

| Variant | I->T R@1 | I->T R@5 | T->I R@1 |
|---|---|---|---|
| FP32 (reference) | 85.7 | 97.1 | 67.6 |
| INT8 text encoder only | 74.4 | 92.9 | 56.5 |
| INT8 image encoder only | 85.8 | 97.0 | 67.5 |
| INT8 one image-encoder Linear layer at a time (4 runs) | 85.4 to 85.6 | 96.9 to 97.3 | 67.5 to 67.6 |
| INT8 all, per-channel weight scales | 75.3 | 93.3 | 56.2 |

**What I take from it:**
- The size saving is small because only 27 % of the weights are Linear; the biggest single
  block, the token embedding table, is untouched.
- The image encoder is unaffected by INT8, but it does not get faster either: only 2.1 M of its
  weights are quantized, and converting activations to INT8 for every input adds work.
- The whole accuracy drop comes from the text encoder. Per-channel weight scales do not fix it,
  so the weights are stored accurately enough; the likely cause is quantizing the text
  encoder's activations with a single scale (outliers). This is a hypothesis, not yet measured.

## Step 5: Before/after comparison (28 Nov 2026)

Full table: `results/comparison_fp32_vs_int8.md` (CPU against CPU, same 1,000 images, seed 43).

**Image by image (image to text, top-1 caption):**
- The top-1 caption changed for 515 of 1,000 images. This counts every change, including a
  switch from one correct caption to another correct caption of the same image (each image has
  five), so it overstates the damage.
- What matters: 147 images went from correct to wrong and 37 from wrong to correct, a net loss
  of 110 images. That is exactly the 11-point R@1 drop.
- So INT8 does not just move a few borderline images: it changes the ranking for about half of
  them, which fits a systematic distortion of the text embeddings.

**Latency:** neither change passes the rough noise check (gap between means larger than the two
standard deviations added together). Image encoder +15.6 %, text encoder -10.2 %, both within
run-to-run noise. Honest summary: dynamic INT8 did not make either encoder measurably faster on
this CPU.

## Step 6: Analysis (28 Nov 2026)

### What changed
- **Reproduction:** FP32 MobileCLIP-S0 on Flickr30k matches the paper within 0.2 points on all
  six recall numbers (image to text R@1 85.7 vs 85.9, R@5 97.1 vs 97.1).
- **Compression:** dynamic INT8 on all 20 Linear layers made the weights 20.4 % smaller
  (215.4 -> 171.4 MB), cost 11.0 points of image-to-text R@1 (85.7 -> 74.7) and 4.1 points of
  R@5, and gave no measurable speed-up on the CPU.
- **Where the cost comes from:** entirely the text encoder. The image encoder can be quantized
  this way for free (85.8), but it gains almost nothing in size (2.1 M weights) or speed.

### What surprised us
1. **TF32 is on by default for GPU convolutions,** so the first "FP32" GPU run was not pure FP32.
   It did not change recall, but turning it off doubled GPU latency (7.8 -> 17.4 ms, image).
2. **Only 27 % of S0 can be dynamically quantized.** The text encoder is 79 % of the parameters,
   and over half of it is a single token-embedding table that dynamic INT8 cannot touch.
3. **The accuracy drop was 10 to 20 times bigger than I expected,** and all of it came from the
   small text transformer, not from the image encoder.
4. **Per-channel weight scales did not help** (75.3 vs 74.7), which points away from the weights
   and toward the activations.
5. **INT8 was not faster.** Converting activations to INT8 for every input costs time, and most
   of the computation (convolutions, embedding lookup) stays FP32 anyway.
6. **Laptop timings are noisy:** the same FP32 CPU measurement moved about 5 % between two runs.

### Main limitations
- **Small evaluation set:** 1,000 images, so one image is 0.1 points of image-to-text R@1. The
  0.2-point gap to the paper is 2 images and should not be over-read.
- **One dataset:** only Flickr30k retrieval. The paper also reports ImageNet, COCO and a
  38-dataset average; the INT8 effect could differ there.
- **One compression method:** PyTorch dynamic INT8 on Linear layers only. Static quantization
  (with calibration data), quantizing the embedding table, FP16 on the GPU, or quantization-aware
  training could give very different trade-offs.
- **The activation-outlier explanation is a hypothesis.** I did not measure the text encoder's
  activation ranges, and I did not test the 16 text Linear layers one at a time.
- **One machine, one runtime:** Intel Core Ultra 9 185H CPU (8 threads) and an RTX 3000 Ada
  laptop GPU, with PyTorch. Phones (the paper's target) use different INT8 hardware and
  runtimes such as Core ML, where INT8 could be much faster.
- **Latency method:** batch size 1, 100 runs after 10 warm-up runs, on a laptop with other
  programs and power management active. The noise check is a rough rule, not a statistical test.
- **Protocol match with the paper is likely but not proven:** the paper says "DataComp
  evaluation" but does not state the Flickr30k split or preprocessing details.
- **Software:** Python 3.14 and torch 2.14 are newer than what Apple tested, and PyTorch has
  deprecated the quantization API used here.
- **No calibration data choice was needed** (dynamic quantization has none). A static method
  would add that choice, and its result would depend on which images are used to calibrate.
