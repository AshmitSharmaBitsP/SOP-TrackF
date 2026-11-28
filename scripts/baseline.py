r"""Step 3: evaluate the unmodified MobileCLIP-S0 (FP32) on Flickr30k.

Measures, on both the GPU and the CPU:
  - retrieval Recall@1/5/10, image->text and text->image (headline: image->text R@1, R@5)
  - latency of encoding one image and one caption (batch size 1), mean and std over
    TIMED_RUNS runs after WARMUP_RUNS warm-up runs
and the size of the model weights. All settings come from scripts/config.py.

Why both devices: PyTorch's INT8 quantization (step 4) runs on the CPU only, so the fair
"before" number for it is the CPU one. The GPU numbers show the model's normal speed.

Run from the repo root:
    .\.venv\Scripts\python.exe scripts\baseline.py
Outputs go to results/baseline/.
"""

import csv
import os
import time

import numpy as np
import torch

import common
import config


def main():
    run_dir = common.start_run("baseline" + common.run_suffix())
    common.set_seed(config.SEED)
    torch.set_num_threads(config.CPU_THREADS)
    print(f"seed: {config.SEED}   cpu threads: {config.CPU_THREADS}   "
          f"GPU TF32 allowed: {torch.backends.cudnn.allow_tf32}")

    # 1. Data
    images, captions, caption_to_image = common.load_flickr30k(
        config.DATA_DIR, config.NUM_IMAGES, config.SEED)
    print(f"data: {len(images)} images, {len(captions)} captions"
          + ("" if config.NUM_IMAGES is None else "  [random subset: NOT comparable with the paper]"))

    # 2. Model (FP32) and its size
    model, preprocess, tokenizer = common.load_model()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    size_mb = common.model_size_mb(model)
    file_mb = os.path.getsize(config.CHECKPOINT) / 1e6
    print(f"model: {config.MODEL_NAME}, {params:.1f} M parameters, "
          f"{size_mb:.1f} MB as saved weights (checkpoint file on disk: {file_mb:.1f} MB)")

    # 3. Preprocess everything once, so both devices see identical inputs
    pixels = torch.stack([preprocess(img) for img in images])
    tokens = tokenizer(captions)
    print(f"inputs: images {tuple(pixels.shape)}, tokens {tuple(tokens.shape)}")

    # Inputs for timing: one image and one caption picked with the seed
    rng = np.random.default_rng(config.SEED)
    i, j = int(rng.integers(len(images))), int(rng.integers(len(captions)))
    one_image, one_caption = pixels[i:i + 1], tokens[j:j + 1]
    print(f"timing inputs: image #{i}, caption #{j}")

    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    metrics = {"model": config.MODEL_NAME, "precision": "fp32", "parameters_million": round(params, 2),
               "size_mb": round(size_mb, 2), "checkpoint_file_mb": round(file_mb, 2),
               "num_images": len(images), "num_captions": len(captions),
               "paper_target": common.PAPER_FLICKR30K_S0, "devices": {}}
    raw_rows, embeddings = [], {}

    for device in devices:
        print(f"\n=== {device.upper()} ===")
        recall, seconds, img_emb, txt_emb = common.evaluate(model, pixels, tokens, caption_to_image, device)
        embeddings[device] = (img_emb, txt_emb)
        print(f"retrieval (took {seconds:.1f} s):")
        for direction in ("image_to_text", "text_to_image"):
            got, paper = recall[direction], common.PAPER_FLICKR30K_S0[direction]
            print(f"  {direction:14s} " + "   ".join(
                f"{k} {got[k]:5.1f} (paper {paper[k]}, gap {got[k] - paper[k]:+.1f})" for k in got))

        latency = common.measure_latency(model, one_image, one_caption, device)
        summary = {enc: common.summarize(ts) for enc, ts in latency.items()}
        for enc, s in summary.items():
            print(f"  latency {enc:13s} mean {s['mean_ms']:7.2f} ms  std {s['std_ms']:6.2f}  "
                  f"median {s['median_ms']:7.2f}  ({s['runs']} runs after {config.WARMUP_RUNS} warm-up)")
            raw_rows += [(device, enc, k, round(ms, 4)) for k, ms in enumerate(latency[enc])]
        metrics["devices"][device] = {"retrieval": recall, "eval_seconds": round(seconds, 2),
                                      "latency": summary}

    # 4. Same model on two devices should give (almost) the same embeddings
    if len(embeddings) == 2:
        (gi, gt), (ci, ct) = embeddings["cuda"], embeddings["cpu"]
        diff = max((gi - ci).abs().max().item(), (gt - ct).abs().max().item())
        metrics["max_embedding_difference_gpu_vs_cpu"] = diff
        print(f"\nlargest difference between GPU and CPU embeddings: {diff:.2e}")

    # 5. Save raw outputs
    metrics.update({"settings": common.settings(), "environment": common.environment(),
                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    common.save_json(metrics, os.path.join(run_dir, "metrics.json"))
    with open(os.path.join(run_dir, "latency_raw.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "encoder", "run", "ms"])
        writer.writerows(raw_rows)
    # Top-1 caption chosen for every image on the CPU: lets step 5 see which images change
    img_emb, txt_emb = embeddings["cpu"]
    top1 = (img_emb @ txt_emb.T).argmax(dim=1)
    with open(os.path.join(run_dir, "image_to_text_top1_cpu.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "top1_caption", "correct"])
        for k, c in enumerate(top1.tolist()):
            writer.writerow([k, c, int(caption_to_image[c].item() == k)])
    print(f"\nwrote {run_dir}{os.sep}: metrics.json, latency_raw.csv, image_to_text_top1_cpu.csv, run.log")


if __name__ == "__main__":
    main()
