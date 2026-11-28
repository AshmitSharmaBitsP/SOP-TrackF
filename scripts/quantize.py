r"""Step 4: compress MobileCLIP-S0 with post-training dynamic quantization, then evaluate it
in exactly the same way as the FP32 baseline.

Method: torch.ao.quantization.quantize_dynamic on every nn.Linear layer.
  - Weights of each Linear layer are converted once to INT8 (one scale per tensor).
  - Activations are converted to INT8 on the fly, separately for every input ("dynamic"),
    so no calibration data is needed.
  - Everything else stays FP32: the token Embedding table (47 % of the parameters), all
    Conv2d layers (24 %), norms and pooling. Dynamic quantization does not support them.
  - PyTorch runs these quantized layers on the CPU only, so all numbers here are CPU numbers.
    Compare them with the CPU row of results/baseline/.

Settings come from scripts/config.py (SEED, NUM_IMAGES, QUANT_DTYPE, ...).

Run from the repo root:
    .\.venv\Scripts\python.exe scripts\quantize.py
Outputs go to results/quant_<dtype>_dynamic/.
"""

import csv
import os
import time

import numpy as np
import torch

import common
import config

DTYPES = {"int8": torch.qint8, "float16": torch.float16}


def main():
    name = f"quant_{config.QUANT_DTYPE}_dynamic" + common.run_suffix()
    run_dir = common.start_run(name)
    common.set_seed(config.SEED)
    torch.set_num_threads(config.CPU_THREADS)
    print(f"seed: {config.SEED}   cpu threads: {config.CPU_THREADS}   "
          f"quantized engine: {torch.backends.quantized.engine}")

    # 1. Same data and inputs as the baseline
    images, captions, caption_to_image = common.load_flickr30k(
        config.DATA_DIR, config.NUM_IMAGES, config.SEED)
    print(f"data: {len(images)} images, {len(captions)} captions"
          + ("" if config.NUM_IMAGES is None else "  [random subset: NOT comparable with the paper]"))
    model, preprocess, tokenizer = common.load_model()
    pixels = torch.stack([preprocess(img) for img in images])
    tokens = tokenizer(captions)
    rng = np.random.default_rng(config.SEED)
    i, j = int(rng.integers(len(images))), int(rng.integers(len(captions)))
    one_image, one_caption = pixels[i:i + 1], tokens[j:j + 1]
    print(f"timing inputs: image #{i}, caption #{j}  (same as the baseline)")

    # 2. Quantize
    size_fp32 = common.model_size_mb(model)
    linear_layers = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    t0 = time.perf_counter()
    qmodel = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=DTYPES[config.QUANT_DTYPE])
    quant_seconds = time.perf_counter() - t0
    qmodel.eval()

    # Which layers were converted? (compare module types before and after)
    after = dict(qmodel.named_modules())
    converted = [(n, m.in_features, m.out_features, m.weight.numel())
                 for n, m in linear_layers.items() if type(after[n]) is not torch.nn.Linear]
    converted_params = sum(c[3] for c in converted)
    total_params = sum(p.numel() for p in model.parameters())
    by_part = {part: sum(c[3] for c in converted if c[0].startswith(part))
               for part in ("image_encoder", "text_encoder")}
    print(f"quantized {len(converted)} of {len(linear_layers)} Linear layers to {config.QUANT_DTYPE} "
          f"in {quant_seconds:.1f} s: {converted_params / 1e6:.2f} M weights = "
          f"{100 * converted_params / total_params:.1f} % of all {total_params / 1e6:.1f} M parameters "
          f"(image encoder {by_part['image_encoder'] / 1e6:.2f} M, text encoder {by_part['text_encoder'] / 1e6:.2f} M)")
    with open(os.path.join(run_dir, "quantized_layers.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "in_features", "out_features", "weights", "new_type"])
        for n, fin, fout, w in converted:
            writer.writerow([n, fin, fout, w, type(after[n]).__module__ + "." + type(after[n]).__name__])

    # 3. Size: measured in memory, and as a real file in checkpoints/ (ignored by Git)
    size_q = common.model_size_mb(qmodel)
    ckpt = os.path.join("checkpoints", f"{config.MODEL_NAME}_{config.QUANT_DTYPE}_dynamic.pt")
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(qmodel.state_dict(), ckpt)
    file_q = os.path.getsize(ckpt) / 1e6
    print(f"size: FP32 {size_fp32:.1f} MB -> {config.QUANT_DTYPE} {size_q:.1f} MB "
          f"({100 * (1 - size_q / size_fp32):.1f} % smaller, {size_fp32 / size_q:.2f}x); "
          f"saved file {ckpt}: {file_q:.1f} MB")

    # 4. Same evaluation and timing as the baseline, CPU only
    print("\n=== CPU ===")
    recall, seconds, img_emb, txt_emb = common.evaluate(qmodel, pixels, tokens, caption_to_image, "cpu")
    print(f"retrieval (took {seconds:.1f} s):")
    for direction in ("image_to_text", "text_to_image"):
        got, paper = recall[direction], common.PAPER_FLICKR30K_S0[direction]
        print(f"  {direction:14s} " + "   ".join(
            f"{k} {got[k]:5.1f} (paper {paper[k]}, gap {got[k] - paper[k]:+.1f})" for k in got))
    latency = common.measure_latency(qmodel, one_image, one_caption, "cpu")
    summary = {enc: common.summarize(ts) for enc, ts in latency.items()}
    raw_rows = []
    for enc, s in summary.items():
        print(f"  latency {enc:13s} mean {s['mean_ms']:7.2f} ms  std {s['std_ms']:6.2f}  "
              f"median {s['median_ms']:7.2f}  ({s['runs']} runs after {config.WARMUP_RUNS} warm-up)")
        raw_rows += [("cpu", enc, k, round(ms, 4)) for k, ms in enumerate(latency[enc])]

    # 5. Save raw outputs (same files as the baseline, so step 5 can compare them directly)
    metrics = {"model": config.MODEL_NAME, "precision": f"dynamic {config.QUANT_DTYPE} (nn.Linear only)",
               "method": "torch.ao.quantization.quantize_dynamic, per-tensor weight scales",
               "quantized_engine": torch.backends.quantized.engine,
               "quantized_linear_layers": len(converted), "linear_layers_total": len(linear_layers),
               "quantized_weights_million": round(converted_params / 1e6, 2),
               "quantized_share_of_parameters_percent": round(100 * converted_params / total_params, 1),
               "quantized_weights_by_encoder_million": {k: round(v / 1e6, 2) for k, v in by_part.items()},
               "size_mb": round(size_q, 2), "size_fp32_mb": round(size_fp32, 2), "saved_file_mb": round(file_q, 2),
               "num_images": len(images), "num_captions": len(captions),
               "paper_target": common.PAPER_FLICKR30K_S0,
               "devices": {"cpu": {"retrieval": recall, "eval_seconds": round(seconds, 2), "latency": summary}},
               "settings": common.settings(), "environment": common.environment(),
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    common.save_json(metrics, os.path.join(run_dir, "metrics.json"))
    with open(os.path.join(run_dir, "latency_raw.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "encoder", "run", "ms"])
        writer.writerows(raw_rows)
    top1 = (img_emb @ txt_emb.T).argmax(dim=1)
    with open(os.path.join(run_dir, "image_to_text_top1_cpu.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "top1_caption", "correct"])
        for k, c in enumerate(top1.tolist()):
            writer.writerow([k, c, int(caption_to_image[c].item() == k)])
    print(f"\nwrote {run_dir}{os.sep}: metrics.json, quantized_layers.csv, latency_raw.csv, "
          f"image_to_text_top1_cpu.csv, run.log")


if __name__ == "__main__":
    main()
