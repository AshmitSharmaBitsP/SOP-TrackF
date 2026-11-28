# FP32 vs dynamic INT8: MobileCLIP-S0 on Flickr30k

Both columns: CPU (Intel64 Family 6 Model 170 Stepping 4, GenuineIntel), 8 threads, 200 images / 1000 captions, seed 43. Latency: 100 timed runs after 10 warm-up runs, mean ± standard deviation.
Compressed model: dynamic int8 (nn.Linear only), 20 Linear layers, 27.3 % of all parameters.

| Metric | FP32 | INT8 dynamic | Change | Paper (FP32) |
|---|---|---|---|---|
| Image to text R@1 (%) | 95.5 | 87.0 | -8.5 points | 85.9 |
| Image to text R@5 (%) | 100.0 | 99.0 | -1.0 points | 97.1 |
| Image to text R@10 (%) | 100.0 | 100.0 | +0.0 points | 98.8 |
| Text to image R@1 (%) | 81.0 | 75.5 | -5.5 points | 67.7 |
| Text to image R@5 (%) | 96.2 | 93.8 | -2.4 points | 88.8 |
| Text to image R@10 (%) | 98.5 | 97.4 | -1.1 points | 93.3 |
| Size of saved weights (MB) | 215.38 | 171.35 | -20.4 % (1.26x smaller) |  |
| Image encoder latency, batch 1 (ms) | 108.22 ± 16.29 | 107.16 ± 10.23 | -1.0 % (within run-to-run noise) |  |
| Text encoder latency, batch 1 (ms) | 38.23 ± 4.22 | 29.42 ± 5.39 | -23.0 % (within run-to-run noise) |  |

## Image by image (image to text, top-1 caption)

- Top-1 caption changed for 87 of 200 images.
- Correct before, wrong after: 21. Wrong before, correct after: 4. Net: -17 images.

## Context: FP32 on the GPU (not comparable with the CPU columns)

- NVIDIA RTX 3000 Ada Generation Laptop GPU: image encoder 25.11 ms, text encoder 10.41 ms, image to text R@1 95.5. Dynamic quantization has no GPU version in PyTorch.

Noise check: a latency change is called a clear difference only if the gap between the two means is larger than the two standard deviations added together. This is a rough rule, not a statistical test.
