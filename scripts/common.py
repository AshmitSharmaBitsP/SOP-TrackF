"""Shared code for baseline.py and quantize.py.

Both scripts call these same functions, so the original and the compressed model are
evaluated in exactly the same way: same data, same preprocessing, same metric, same timing.
"""

import io
import json
import os
import platform
import random
import sys
import tarfile
import time
import warnings

import numpy as np
import torch
from PIL import Image

import config

# Apple's code imports from an old timm path; timm warns about it on every run. Harmless.
warnings.filterwarnings("ignore", message="Importing from timm.models.layers is deprecated")

# Paper target: Vasu et al., MobileCLIP (CVPR 2024), arXiv 2311.17049 v2, Table 20,
# MobileCLIP-S0, Flickr30k zero-shot retrieval.
PAPER_FLICKR30K_S0 = {
    "image_to_text": {"R@1": 85.9, "R@5": 97.1, "R@10": 98.8},
    "text_to_image": {"R@1": 67.7, "R@5": 88.8, "R@10": 93.3},
}


# ---------------------------------------------------------------------------- housekeeping

def set_seed(seed):
    """Seed every random number generator we use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Also fix GPU precision here, since every script calls set_seed first (see config.py).
    torch.backends.cudnn.allow_tf32 = config.GPU_ALLOW_TF32
    torch.backends.cuda.matmul.allow_tf32 = config.GPU_ALLOW_TF32


class Tee:
    """Send everything printed to the console into a log file as well."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def run_suffix():
    """Runs on a random subset go to their own folders (e.g. results/baseline_n200), so a quick
    rerun can never overwrite the full 1,000-image results."""
    return "" if config.NUM_IMAGES is None else f"_n{config.NUM_IMAGES}"


def start_run(name):
    """Create results/<name>/, copy console output (including warnings) into run.log,
    and return the folder."""
    run_dir = os.path.join(config.RESULTS_DIR, name)
    os.makedirs(run_dir, exist_ok=True)
    log_file = open(os.path.join(run_dir, "run.log"), "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print("command:", " ".join([os.path.basename(sys.executable)] + sys.argv))
    print("started:", time.strftime("%Y-%m-%d %H:%M:%S"))
    return run_dir


def settings():
    """All values from config.py, so each result records the settings that produced it."""
    return {k: v for k, v in vars(config).items() if k.isupper()}


def environment():
    import mobileclip  # noqa: F401  (only to prove it imports)
    return {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu": platform.processor(),
        "cpu_threads_used": torch.get_num_threads(),
    }


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ---------------------------------------------------------------------------- data

def load_flickr30k(data_dir, num_images, seed):
    """Read the test shards. Returns (images, captions, caption_to_image).

    images            list of PIL images
    captions          list of all captions (5 per image)
    caption_to_image  caption_to_image[j] = index of the image that caption j describes
    """
    samples = []
    for shard in sorted(f for f in os.listdir(data_dir) if f.endswith(".tar")):
        grouped = {}
        with tarfile.open(os.path.join(data_dir, shard)) as tar:
            for member in tar.getmembers():
                if member.isfile():
                    key, ext = os.path.splitext(member.name)
                    grouped.setdefault(key, {})[ext.lower()] = tar.extractfile(member).read()
        for key in sorted(grouped):
            files = grouped[key]
            image_bytes = files.get(".jpg") or files.get(".jpeg") or files.get(".png") or files.get(".webp")
            text = files[".txt"].decode("utf-8")
            caps = [c.strip() for c in text.splitlines() if c.strip()]
            samples.append((image_bytes, caps))

    if num_images is not None and num_images < len(samples):
        rng = np.random.default_rng(seed)
        keep = sorted(rng.choice(len(samples), size=num_images, replace=False).tolist())
        samples = [samples[i] for i in keep]

    images, captions, caption_to_image = [], [], []
    for i, (image_bytes, caps) in enumerate(samples):
        images.append(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        captions.extend(caps)
        caption_to_image.extend([i] * len(caps))
    return images, captions, torch.tensor(caption_to_image)


# ---------------------------------------------------------------------------- model

def load_model():
    """MobileCLIP-S0 in FP32 on the CPU, in eval mode, re-parameterized for inference
    (Apple's loader does this by default: training-time parallel branches are merged)."""
    import mobileclip
    model, _, preprocess = mobileclip.create_model_and_transforms(
        config.MODEL_NAME, pretrained=config.CHECKPOINT)
    tokenizer = mobileclip.get_tokenizer(config.MODEL_NAME)
    return model.eval(), preprocess, tokenizer


def model_size_mb(model):
    """Bytes of the weights when saved with torch.save, i.e. what you would ship."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 1e6


# ---------------------------------------------------------------------------- evaluation

@torch.no_grad()
def embed_images(model, pixels, device):
    out = []
    for i in range(0, len(pixels), config.BATCH_SIZE):
        batch = pixels[i:i + config.BATCH_SIZE].to(device)
        out.append(model.encode_image(batch, normalize=True).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_texts(model, tokens, device):
    out = []
    for i in range(0, len(tokens), config.BATCH_SIZE):
        batch = tokens[i:i + config.BATCH_SIZE].to(device)
        out.append(model.encode_text(batch, normalize=True).float().cpu())
    return torch.cat(out)


def recall_at_k(image_emb, text_emb, caption_to_image, ks):
    """Retrieval recall in percent, defined as in clip_benchmark (used by DataComp).

    image->text: an image counts as a hit at K if ANY of its true captions is among the
                 K captions most similar to it.
    text->image: a caption counts as a hit at K if its image is among the K images most
                 similar to it.
    """
    similarity = image_emb @ text_emb.T                   # [num_images, num_captions]
    num_images = image_emb.shape[0]
    # positive[i, j] is True when caption j belongs to image i
    positive = caption_to_image.unsqueeze(0) == torch.arange(num_images).unsqueeze(1)

    results = {"image_to_text": {}, "text_to_image": {}}
    for k in ks:
        top_captions = similarity.topk(k, dim=1).indices  # [num_images, k]
        hit_i2t = positive.gather(1, top_captions).any(dim=1)
        top_images = similarity.T.topk(k, dim=1).indices  # [num_captions, k]
        hit_t2i = (top_images == caption_to_image.unsqueeze(1)).any(dim=1)
        results["image_to_text"][f"R@{k}"] = round(100 * hit_i2t.float().mean().item(), 2)
        results["text_to_image"][f"R@{k}"] = round(100 * hit_t2i.float().mean().item(), 2)
    return results


def evaluate(model, pixels, tokens, caption_to_image, device):
    model.to(device)
    t0 = time.perf_counter()
    image_emb = embed_images(model, pixels, device)
    text_emb = embed_texts(model, tokens, device)
    seconds = time.perf_counter() - t0
    return recall_at_k(image_emb, text_emb, caption_to_image, config.RECALL_AT), seconds, image_emb, text_emb


# ---------------------------------------------------------------------------- timing

@torch.no_grad()
def time_runs(fn, device):
    """Run fn WARMUP_RUNS times untimed, then TIMED_RUNS times timed. Returns milliseconds.
    On the GPU, work is queued and runs later, so we wait for it (synchronize) before
    reading the clock; otherwise we would only time how long it takes to queue the work."""
    for _ in range(config.WARMUP_RUNS):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(config.TIMED_RUNS):
        t0 = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return times


def summarize(times):
    t = np.array(times)
    return {"runs": len(t), "mean_ms": round(float(t.mean()), 3), "std_ms": round(float(t.std(ddof=1)), 3),
            "median_ms": round(float(np.median(t)), 3), "min_ms": round(float(t.min()), 3),
            "max_ms": round(float(t.max()), 3)}


def measure_latency(model, one_image, one_caption, device):
    """Batch size 1, as in the paper: time to encode one image and one caption."""
    model.to(device)
    x, t = one_image.to(device), one_caption.to(device)
    return {
        "image_encoder": time_runs(lambda: model.encode_image(x), device),
        "text_encoder": time_runs(lambda: model.encode_text(t), device),
    }
