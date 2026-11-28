"""All settings for the experiments live here, in one place.

To change an experiment (for example for the live rerun), edit a value below and run the
same command again. Every script reads these values and saves them into its results, so
each result folder records the settings that produced it.
"""

# --- Randomness -------------------------------------------------------------------------
# The task asks for the last two digits of my ID number (2023A7PS0643P) as the seed.
# It is used for every random choice: picking a random subset of images (NUM_IMAGES below)
# and the random inputs used for timing.
SEED = 43

# --- Model --------------------------------------------------------------------------------
MODEL_NAME = "mobileclip_s0"
CHECKPOINT = "checkpoints/mobileclip_s0.pt"

# --- Evaluation data ----------------------------------------------------------------------
DATA_DIR = "data/flickr30k/test"   # downloaded by scripts/prepare_data.py
# How many of the 1,000 test images to evaluate on. None = all 1,000 (needed to compare with
# the paper). A smaller number picks a random subset using SEED, which is useful for a quick
# live rerun, but its recall is NOT comparable with the paper.
NUM_IMAGES = None
RECALL_AT = (1, 5, 10)             # report Recall@1, @5 and @10
BATCH_SIZE = 64                    # images or captions per forward pass during evaluation

# --- Timing -------------------------------------------------------------------------------
WARMUP_RUNS = 10                   # untimed runs first, so one-off start-up costs are excluded
TIMED_RUNS = 100                   # timed runs; we report mean and standard deviation
CPU_THREADS = 8                    # fixed so CPU timings are comparable between runs

# --- GPU precision --------------------------------------------------------------------------
# By default PyTorch lets NVIDIA GPUs run convolutions in TF32, a faster mode with fewer
# mantissa bits than FP32. Our first baseline run showed this makes GPU embeddings differ from
# CPU ones by up to ~6e-4 (results/baseline/tf32_check.log). False = true FP32 on the GPU.
GPU_ALLOW_TF32 = False

# --- Compression (used from step 4) -------------------------------------------------------
# Post-training dynamic quantization of every nn.Linear layer (PyTorch, CPU only).
# "int8"    = weights stored as 8-bit integers (the main experiment)
# "float16" = weights stored as 16-bit floats. Tested on 28 Nov: FAILS on this laptop, because
#             PyTorch's only quantization engine here (onednn) has no FP16 dynamic Linear
#             (results/quant_float16_dynamic_n200/run.log). Kept for machines that support it.
QUANT_DTYPE = "int8"

# --- Output -------------------------------------------------------------------------------
RESULTS_DIR = "results"
