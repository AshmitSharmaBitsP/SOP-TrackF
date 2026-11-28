# FP32 vs dynamic INT8: MobileCLIP-S0 on Flickr30k

Both columns: CPU (Intel64 Family 6 Model 170 Stepping 4, GenuineIntel), 8 threads, 1000 images / 5000 captions, seed 43. Latency: 100 timed runs after 10 warm-up runs, mean ± standard deviation.
Compressed model: dynamic int8 (nn.Linear only), 20 Linear layers, 27.3 % of all parameters.

| Metric | FP32 | INT8 dynamic | Change | Paper (FP32) |
|---|---|---|---|---|
| Image to text R@1 (%) | 85.7 | 74.7 | -11.0 points | 85.9 |
| Image to text R@5 (%) | 97.1 | 93.0 | -4.1 points | 97.1 |
| Image to text R@10 (%) | 98.7 | 96.7 | -2.0 points | 98.8 |
| Text to image R@1 (%) | 67.56 | 56.24 | -11.3 points | 67.7 |
| Text to image R@5 (%) | 88.68 | 81.44 | -7.2 points | 88.8 |
| Text to image R@10 (%) | 93.36 | 88.64 | -4.7 points | 93.3 |
| Size of saved weights (MB) | 215.38 | 171.35 | -20.4 % (1.26x smaller) |  |
| Image encoder latency, batch 1 (ms) | 48.24 ± 3.03 | 55.76 ± 6.02 | +15.6 % (within run-to-run noise) |  |
| Text encoder latency, batch 1 (ms) | 17.97 ± 1.22 | 16.13 ± 3.22 | -10.2 % (within run-to-run noise) |  |

## Image by image (image to text, top-1 caption)

- Top-1 caption changed for 515 of 1000 images.
- Correct before, wrong after: 147. Wrong before, correct after: 37. Net: -110 images.

## Context: FP32 on the GPU (not comparable with the CPU columns)

- NVIDIA RTX 3000 Ada Generation Laptop GPU: image encoder 17.42 ms, text encoder 7.85 ms, image to text R@1 85.7. Dynamic quantization has no GPU version in PyTorch.

Noise check: a latency change is called a clear difference only if the gap between the two means is larger than the two standard deviations added together. This is a rough rule, not a statistical test.
