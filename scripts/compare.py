r"""Step 5: before/after comparison of the FP32 baseline and the quantized model.

Reads the saved outputs only (no model is run):
  results/baseline/                     FP32, from baseline.py
  results/quant_<QUANT_DTYPE>_dynamic/  compressed, from quantize.py
and writes results/comparison_fp32_vs_<QUANT_DTYPE>.md (a table to read) and .json.

The fair comparison is CPU against CPU, because PyTorch's dynamic quantization runs only on
the CPU. The FP32 GPU numbers are shown for context only.

Run from the repo root:
    .\.venv\Scripts\python.exe scripts\compare.py
"""

import csv
import json
import os

import common
import config


def load(run):
    folder = os.path.join(config.RESULTS_DIR, run)
    with open(os.path.join(folder, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    with open(os.path.join(folder, "image_to_text_top1_cpu.csv"), encoding="utf-8") as f:
        top1 = {int(r["image"]): (int(r["top1_caption"]), r["correct"] == "1") for r in csv.DictReader(f)}
    return metrics, top1


def main():
    dtype = config.QUANT_DTYPE
    suffix = common.run_suffix()
    before, top_before = load("baseline" + suffix)
    after, top_after = load(f"quant_{dtype}_dynamic" + suffix)
    if before["num_images"] != after["num_images"] or before["settings"]["SEED"] != after["settings"]["SEED"]:
        raise SystemExit("The two runs used different images or seeds; rerun both with the same config.")

    b, a = before["devices"]["cpu"], after["devices"]["cpu"]
    rows = []
    for direction, label in (("image_to_text", "Image to text"), ("text_to_image", "Text to image")):
        for k in b["retrieval"][direction]:
            x, y = b["retrieval"][direction][k], a["retrieval"][direction][k]
            paper = common.PAPER_FLICKR30K_S0[direction].get(k)
            rows.append((f"{label} {k} (%)", x, y, f"{y - x:+.1f} points", paper))
    rows.append(("Size of saved weights (MB)", before["size_mb"], after["size_mb"],
                 f"{100 * (after['size_mb'] / before['size_mb'] - 1):+.1f} % ({before['size_mb'] / after['size_mb']:.2f}x smaller)", None))

    latency = {}
    for enc, label in (("image_encoder", "Image encoder"), ("text_encoder", "Text encoder")):
        lb, la = b["latency"][enc], a["latency"][enc]
        change = 100 * (la["mean_ms"] / lb["mean_ms"] - 1)
        # Rough noise check: is the gap between the means larger than the two spreads together?
        clear = abs(la["mean_ms"] - lb["mean_ms"]) > (lb["std_ms"] + la["std_ms"])
        verdict = "clear difference" if clear else "within run-to-run noise"
        latency[enc] = {"fp32": lb, dtype: la, "change_percent": round(change, 1), "verdict": verdict}
        rows.append((f"{label} latency, batch 1 (ms)", f"{lb['mean_ms']:.2f} ± {lb['std_ms']:.2f}",
                     f"{la['mean_ms']:.2f} ± {la['std_ms']:.2f}", f"{change:+.1f} % ({verdict})", None))

    # Image by image: did the top-1 caption change, and did correctness change?
    images = sorted(top_before)
    changed = sum(top_before[i][0] != top_after[i][0] for i in images)
    right_to_wrong = sum(top_before[i][1] and not top_after[i][1] for i in images)
    wrong_to_right = sum(not top_before[i][1] and top_after[i][1] for i in images)
    flips = {"images": len(images), "top1_caption_changed": changed,
             "correct_to_wrong": right_to_wrong, "wrong_to_correct": wrong_to_right,
             "net_change": wrong_to_right - right_to_wrong}

    gpu = before["devices"].get("cuda")
    lines = [
        f"# FP32 vs dynamic {dtype.upper()}: MobileCLIP-S0 on Flickr30k",
        "",
        f"Both columns: CPU ({before['environment']['cpu']}), {config.CPU_THREADS} threads, "
        f"{before['num_images']} images / {before['num_captions']} captions, seed {before['settings']['SEED']}. "
        f"Latency: {b['latency']['image_encoder']['runs']} timed runs after "
        f"{before['settings']['WARMUP_RUNS']} warm-up runs, mean ± standard deviation.",
        f"Compressed model: {after['precision']}, {after['quantized_linear_layers']} Linear layers, "
        f"{after['quantized_share_of_parameters_percent']} % of all parameters.",
        "",
        f"| Metric | FP32 | {dtype.upper()} dynamic | Change | Paper (FP32) |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {m} | {x} | {y} | {c} | {'' if p is None else p} |" for m, x, y, c, p in rows]
    lines += [
        "",
        "## Image by image (image to text, top-1 caption)",
        "",
        f"- Top-1 caption changed for {changed} of {len(images)} images.",
        f"- Correct before, wrong after: {right_to_wrong}. Wrong before, correct after: {wrong_to_right}. "
        f"Net: {wrong_to_right - right_to_wrong:+d} images.",
        "",
        "## Context: FP32 on the GPU (not comparable with the CPU columns)",
        "",
    ]
    if gpu:
        lines += [f"- {before['environment']['gpu']}: image encoder {gpu['latency']['image_encoder']['mean_ms']:.2f} ms, "
                  f"text encoder {gpu['latency']['text_encoder']['mean_ms']:.2f} ms, image to text R@1 "
                  f"{gpu['retrieval']['image_to_text']['R@1']}. Dynamic quantization has no GPU version in PyTorch."]
    lines += ["", "Noise check: a latency change is called a clear difference only if the gap between the "
              "two means is larger than the two standard deviations added together. This is a rough rule, "
              "not a statistical test."]

    out = os.path.join(config.RESULTS_DIR, f"comparison_fp32_vs_{dtype}{suffix}")
    with open(out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    common.save_json({"device": "cpu", "fp32": {"retrieval": b["retrieval"], "size_mb": before["size_mb"]},
                      dtype: {"retrieval": a["retrieval"], "size_mb": after["size_mb"]},
                      "latency": latency, "image_by_image": flips,
                      "paper_target": common.PAPER_FLICKR30K_S0}, out + ".json")
    print("\n".join(lines))
    print(f"\nwrote {out}.md and {out}.json")


if __name__ == "__main__":
    main()
