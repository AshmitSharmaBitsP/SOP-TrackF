r"""Step 2: download the Flickr30k test set and check what is inside it.

Why this dataset: the MobileCLIP paper reports Flickr30k retrieval for MobileCLIP-S0
(Table 20: image->text R@1 85.9, R@5 97.1; text->image R@1 67.7, R@5 88.8), and it says it
uses the DataComp evaluation benchmark. DataComp takes Flickr30k from the Hugging Face
dataset `clip-benchmark/wds_flickr30k`, so we use exactly that copy (test split only).

The data is stored as "WebDataset" shards: .tar files where each image is a .webp/.jpg file
and its captions sit in a .txt file with the same name (one caption per line).

This script:
  1. downloads the test split into data/flickr30k (ignored by Git, about 146 MB),
  2. counts images and captions, and records image sizes,
  3. prints a few example captions and the SHA256 of every shard,
so the evaluation data is documented. No randomness is involved here.

Run from the repo root:
    .\.venv\Scripts\python.exe scripts\prepare_data.py
"""

import hashlib
import io
import os
import tarfile
from collections import Counter

from huggingface_hub import snapshot_download
from PIL import Image

REPO_ID = "clip-benchmark/wds_flickr30k"
DATA_DIR = os.path.join("data", "flickr30k")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

# 1. Download only the test split.
path = snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=DATA_DIR,
                         allow_patterns=["test/*", "*.txt", "*.md"])
test_dir = os.path.join(path, "test")
shards = sorted(f for f in os.listdir(test_dir) if f.endswith(".tar"))
print(f"dataset   {REPO_ID} (test split)")
print(f"folder    {test_dir}")
print(f"shards    {shards}")

# 2. Read every shard: group files by sample name, count images and captions.
n_images, caption_counts, sizes, examples = 0, Counter(), Counter(), []
for shard in shards:
    shard_path = os.path.join(test_dir, shard)
    sha = hashlib.sha256(open(shard_path, "rb").read()).hexdigest()
    print(f"sha256    {shard}  {sha}")
    samples = {}
    with tarfile.open(shard_path) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            key, ext = os.path.splitext(member.name)
            samples.setdefault(key, {})[ext.lower()] = tar.extractfile(member).read()
    for key, files in samples.items():
        image_ext = next((e for e in files if e in IMAGE_EXTS), None)
        if image_ext is None or ".txt" not in files:
            print(f"WARNING   {shard}/{key} has files {sorted(files)}")
            continue
        n_images += 1
        captions = [c.strip() for c in files[".txt"].decode("utf-8").splitlines() if c.strip()]
        caption_counts[len(captions)] += 1
        sizes[Image.open(io.BytesIO(files[image_ext])).size] += 1
        if len(examples) < 3:
            examples.append((f"{shard}/{key}{image_ext}", captions))

# 3. Report.
print(f"images    {n_images}")
print(f"captions  {sum(k * v for k, v in caption_counts.items())} "
      f"(captions per image: {dict(caption_counts)})")
print(f"image sizes (5 most common, width x height): {sizes.most_common(5)}")
print(f"distinct image sizes: {len(sizes)}")
for name, caps in examples:
    print(f"example   {name}")
    for c in caps:
        print(f"            - {c}")
print("DATA OK" if n_images == 1000 else f"CHECK: expected 1000 images, found {n_images}")
