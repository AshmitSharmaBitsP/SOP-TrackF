r"""Diagnostic for step 4: where does the INT8 accuracy drop come from?

Dynamic INT8 quantization of all Linear layers dropped image->text R@1 from 85.7 to 74.7.
This script quantizes parts of the model separately and measures R@1 for each, on the
same 1,000 images, CPU, seed 43:
  (a) only the text encoder's Linear layers
  (b) only the image encoder's Linear layers
  (c) each image-encoder Linear layer on its own
  (d) all Linear layers, but with one INT8 scale per output channel instead of per tensor
It does not change the main result in results/quant_int8_dynamic/; it explains it.

Run from the repo root:
    .\.venv\Scripts\python.exe scripts\diagnose_quant.py
Output: results/quant_int8_dynamic/diagnosis.log (and diagnosis.json)
"""

import copy
import os

import torch
from torch.ao.quantization import (default_dynamic_qconfig, per_channel_dynamic_qconfig,
                                   quantize_dynamic)

import common
import config


def main():
    run_dir = os.path.join(config.RESULTS_DIR, "quant_int8_dynamic")
    os.makedirs(run_dir, exist_ok=True)
    common.start_run(os.path.join("quant_int8_dynamic", "diagnosis_tmp"))  # sets up logging
    common.set_seed(config.SEED)
    torch.set_num_threads(config.CPU_THREADS)

    images, captions, caption_to_image = common.load_flickr30k(config.DATA_DIR, config.NUM_IMAGES, config.SEED)
    model, preprocess, tokenizer = common.load_model()
    pixels = torch.stack([preprocess(img) for img in images])
    tokens = tokenizer(captions)
    print(f"data: {len(images)} images, {len(captions)} captions, seed {config.SEED}, CPU")

    linear_names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    image_linears = [n for n in linear_names if n.startswith("image_encoder")]
    text_linears = [n for n in linear_names if n.startswith("text_encoder")]
    print("image-encoder Linear layers:")
    for n in image_linears:
        m = dict(model.named_modules())[n]
        print(f"  {n}  ({m.in_features} -> {m.out_features})")

    def quantized(names, qconfig=default_dynamic_qconfig):
        return quantize_dynamic(copy.deepcopy(model), {n: qconfig for n in names}, dtype=torch.qint8)

    # FP32 embeddings, computed once and reused
    fp32_img = common.embed_images(model, pixels, "cpu")
    fp32_txt = common.embed_texts(model, tokens, "cpu")

    def score(img_emb, txt_emb):
        r = common.recall_at_k(img_emb, txt_emb, caption_to_image, (1, 5))
        return r["image_to_text"]["R@1"], r["image_to_text"]["R@5"], r["text_to_image"]["R@1"]

    rows = [("FP32 (reference)", *score(fp32_img, fp32_txt))]

    q = quantized(text_linears)
    rows.append(("(a) INT8 text encoder only", *score(fp32_img, common.embed_texts(q, tokens, "cpu"))))

    q = quantized(image_linears)
    q_img = common.embed_images(q, pixels, "cpu")
    rows.append(("(b) INT8 image encoder only", *score(q_img, fp32_txt)))

    for n in image_linears:
        q = quantized([n])
        rows.append((f"(c) INT8 only {n}", *score(common.embed_images(q, pixels, "cpu"), fp32_txt)))

    q = quantized(linear_names, per_channel_dynamic_qconfig)
    rows.append(("(d) INT8 all, per-channel weights",
                 *score(common.embed_images(q, pixels, "cpu"), common.embed_texts(q, tokens, "cpu"))))

    print(f"\n{'variant':70s} {'I->T R@1':>9s} {'I->T R@5':>9s} {'T->I R@1':>9s}")
    for name, a, b, c in rows:
        print(f"{name:70s} {a:9.1f} {b:9.1f} {c:9.1f}")
    common.save_json([{"variant": r[0], "i2t_R@1": r[1], "i2t_R@5": r[2], "t2i_R@1": r[3]} for r in rows],
                     os.path.join(run_dir, "diagnosis.json"))


if __name__ == "__main__":
    main()
    # start_run wrote to a temporary folder; move its log next to the main results.
    # Restore the normal console streams BEFORE closing the log file; closing it first made
    # Python fail at exit (code 120) when it flushed the output streams one last time.
    import sys
    log_file = sys.stdout.file
    sys.stdout, sys.stderr = sys.stdout.stream, sys.stderr.stream
    log_file.close()
    tmp_dir = os.path.join(config.RESULTS_DIR, "quant_int8_dynamic", "diagnosis_tmp")
    os.replace(os.path.join(tmp_dir, "run.log"),
               os.path.join(config.RESULTS_DIR, "quant_int8_dynamic", "diagnosis.log"))
    os.rmdir(tmp_dir)
