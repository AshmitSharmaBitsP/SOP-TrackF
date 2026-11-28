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
