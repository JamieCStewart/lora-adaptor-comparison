# Not verified on the development machine
- **Real DIOR files.** The download was blocked (Hugging Face's file CDN), so the parser has only read the synthetic copy of the layout. `DIOR_SAMPLE=/path pytest tests/test_data.py` runs a smoke test on real files, and `mergedet prepare` stops on anything unexpected.
- **Available training counts and gate0** on real data: unknown until you run them.
- **Near-duplicate threshold** (4 of 64 bits) was not tuned on real aerial images.
- **Loading the real grounding-dino-tiny weights.** The weight file could not be downloaded. The loader was tested by deleting a weight from a tiny checkpoint. The real tokenizer was checked: all class prompts and the 80-class COCO prompt (195 of 256 tokens) map cleanly.
- **Effect of the half-precision cache on real AP.** Checked on the tiny model's outputs only.
- **Everything on a GPU**: speed, peak memory, the 15 GB limit, two GPUs with NCCL. Two processes were tested on CPU with gloo only. GPU training is not bit-reproducible (grid sampling has no deterministic backward pass), so resuming there matches closely rather than exactly.
- **Learning rates and step counts** on real data. The pilot and the length check exist to test them.
- **Base COCO AP.** gate1 is the real test of loading, prompts, scoring and preprocessing together. Do not skip it.
- **The merge checks on trained adapters.** They pass on the tiny model and on the full-size architecture with random weights (108 target layers); gate 3 repeats them on the real adapters.
- **The Kaggle notebook** has not been run on Kaggle. Its commands are parsed by a test and its Python cells compile. Unknown there: dataset paths, whether the installed NVIDIA driver supports CUDA 13 (driver 580 or later), free space in `/tmp`, and current quotas and session limits.
- **Download links** for DIOR and COCO: these hosts were not reachable from here. The layout inside the Zenodo archive is unknown; the parser searches for files by name, and stops on duplicates or gaps.
- **Disk and memory at full size.** 6.7 MB per cached 800x800 image was measured; totals are calculated.

## Verified here, for reference
- Interrupt and resume is bit-identical on CPU. `timeout -s TERM` around a two-process torchrun saves one checkpoint and leaves no process behind.
- Two-process and one-process stage 1 runs give the same predictions to 1e-6 in all 89 files.
- AP matches pycocotools to 1e-9. The report's arithmetic was checked on planted predictions with known answers.
